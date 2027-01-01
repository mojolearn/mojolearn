# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE RUN OF A SOLVE WHOSE PROGRAMS CALL THE LIBRARY, a problem a unit (lane w1254, 2026-12-31; usermodel/asked.mojo is the
mechanism, optimize/asked_search.mojo the rounds that launch these units and answer what they leave pending).

THE WORDS. `q` begins with the AK_* words below, then the family's own words as its other unit reads them; `a` is the
family's own. `s` holds the family's answers from its first word on, then for the whole solve:
    heads    a problem behind another, the first AS_POINT words of the state of each of its three programs, as the run left
             them: what the rounds read, and all they read (the point of a pending ask stands in its tape's row)
    states   a problem behind another: the state of program 0 with the arrays its body saves behind it, then those of the
             other two (`ask_state_words` of no saved array)
    tapes    a problem behind another: a tape a program that is asked
The programs of a problem are its objective, its equalities, its inequalities, in this order (optimize/asked_rules.mojo).

CARE: nothing here is compiled into a kernel that runs a program by the point evaluator. No launch, no allocation, no
module state."""
from optimize.asked_rules import ASKED_OBJECTIVE, ASKED_PROGRAMS, AskedPrograms
from optimize.linalg_body import PF, PI, opt_dot
from optimize.method_problem import opt_min_method_problem, opt_method_matrix_words
from optimize.min_body import opt_min_problem  # lane w1264: `asked_simplex_unit`
from optimize.words import MI_LEN, MW_LEN, XI_LEN
from usermodel.asked import AS_POINT, ask_ended, ask_ends, ask_state_words

#: the first words of `q` (the count of a problem's programs, ASKED_PROGRAMS, is optimize/asked_rules.mojo's, with their codes)
comptime AK_N = 0           # the variables: a point's words
comptime AK_ON = 1           # bit k: program k is asked (its tape is read)
comptime AK_HEADS = 2        # where they stand in `s`, and the words of a problem's states and tapes
comptime AK_STATES = 3
comptime AK_STATE_WORDS = 4
comptime AK_FIRST = 5        # the words of program 0's state, its saved arrays among them
comptime AK_TAPES = 6
comptime AK_TAPE_WORDS = 7
comptime AK_TAPE_AT = 8      # three words: where program k's tape begins among the problem's
comptime AK_LEN = 11

# ---- operation 5's words behind them: optimize/words.mojo MW_*, then where the rest stands in `a`, whose first words are the
# method's floats (XF_*)
comptime AM_X0 = MW_LEN      # the starts, and the words from one problem's to the next's
comptime AM_X0_STRIDE = MW_LEN + 1
comptime AM_BLOCK = MW_LEN + 2
comptime AM_START = MW_LEN + 3   # the caller's hess_inv0 or direc (0: none)
comptime AM_COUNT = MW_LEN + 4   # the problems of the call
comptime AM_LEN = MW_LEN + 5
# ---- its answers: every x (n words a problem), every gradient (n), every info row (XI_LEN), every matrix


@always_inline
def asked_programs(q: PI, t: Int) -> AskedPrograms:
    """Where problem t's states and tapes stand in `s`."""
    var p = AskedPrograms()
    p.on = Int(q[unsafe_offset=AK_ON])
    p.state = Int(q[unsafe_offset=AK_STATES]) + t * Int(q[unsafe_offset=AK_STATE_WORDS])
    p.others = p.state + Int(q[unsafe_offset=AK_FIRST])
    p.each = ask_state_words(Int(q[unsafe_offset=AK_N]))
    var tapes = Int(q[unsafe_offset=AK_TAPES]) + t * Int(q[unsafe_offset=AK_TAPE_WORDS])
    p.tape = tapes + Int(q[unsafe_offset=AK_TAPE_AT])
    p.tape_eq = tapes + Int(q[unsafe_offset=AK_TAPE_AT + 1])
    p.tape_iq = tapes + Int(q[unsafe_offset=AK_TAPE_AT + 2])
    return p^


@always_inline
def asked_ended(s: PF, p: AskedPrograms) -> Bool:
    """Whether the problem ended in an earlier round of its batch: its answers and its heads stand as that run wrote them."""
    return ask_ended(p.state_of(s, ASKED_OBJECTIVE))


@always_inline
def asked_run_ends(q: PI, s: PF, t: Int, p: AskedPrograms):
    """What problem t's run left in its states, into the heads."""
    var heads = s.unsafe_offset(Int(q[unsafe_offset=AK_HEADS]) + t * ASKED_PROGRAMS * AS_POINT)
    for k in range(ASKED_PROGRAMS):  # small-loop(a problem's programs)
        var state = p.state_of(s, k)
        for e in range(AS_POINT):  # small-loop(a state's first words)
            heads[unsafe_offset=k * AS_POINT + e] = state[unsafe_offset=e]


@always_inline
def asked_solve_ends(q: PI, s: PF, t: Int, p: AskedPrograms):
    """`asked_run_ends` of a whole solve: a run that left nothing pending was the problem's last (`asked_ended`)."""
    if not p.ended(s):
        ask_ends(p.state_of(s, ASKED_OBJECTIVE))
    asked_run_ends(q, s, t, p)


@always_inline
def asked_method_unit[METHOD: Int](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Problem t by METHOD (operation 5's codes, but for trust-constr), its objective a program that calls the library:
    optimize/method_problem.mojo's one entry, which every other caller of the method runs."""
    var own = q.unsafe_offset(AK_LEN)
    var n = Int(q[unsafe_offset=AK_N])
    var p = asked_programs(q, t)
    if asked_ended(s, p):
        return
    var count = Int(own[unsafe_offset=AM_COUNT])
    var square = opt_method_matrix_words(METHOD, n)
    var gradients = s.unsafe_offset(count * n)
    var rows = s.unsafe_offset(2 * count * n)
    var matrix = s.unsafe_offset(count * (2 * n + XI_LEN) + t * square)
    if Int(own[unsafe_offset=AM_START]) > 0:  # a run begins with the caller's matrix (one that resumes loads its own over it)
        var start = a.unsafe_offset(Int(own[unsafe_offset=AM_START]))
        for e in range(square):  # small-loop(over the matrix)
            matrix[unsafe_offset=e] = start[unsafe_offset=e]
    opt_min_method_problem[METHOD, True](
        0, a.unsafe_offset(Int(own[unsafe_offset=AM_X0]) + t * Int(own[unsafe_offset=AM_X0_STRIDE])),
        p.tape_of(s, ASKED_OBJECTIVE), p.state_of(s, ASKED_OBJECTIVE), s.unsafe_offset(t * n), gradients.unsafe_offset(t * n),
        rows.unsafe_offset(t * XI_LEN), matrix, own, a, ws, a.unsafe_offset(Int(own[unsafe_offset=AM_BLOCK])))
    asked_solve_ends(q, s, t, p)


@always_inline
def matrix_times_unit(t: Int, q: PI, s: PF):
    """Number t of H p (lane w1432): `s` holds H, n x n by rows, then p, then the product; `q`: n."""
    var n = Int(q[unsafe_offset=0])
    s[unsafe_offset=n * n + n + t] = opt_dot(s.unsafe_offset(t * n), s.unsafe_offset(n * n), n)


@always_inline
def asked_simplex_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Problem t of the family table's operation 4 by Nelder-Mead, for a call that keeps its iterates (lane w1264; the same words behind
    AK_LEN, the block operation 4's; any other call: optimize/asked_run.mojo). Its answer: x (n), n words without a meaning, the info
    row (MI_LEN)."""
    var own = q.unsafe_offset(AK_LEN)
    var n = Int(q[unsafe_offset=AK_N])
    var x = s.unsafe_offset(t * (2 * n + MI_LEN))
    var p = asked_programs(q, t)
    opt_min_problem[True](  # (which leaves a problem that ended as it stands)
        0, a.unsafe_offset(Int(own[unsafe_offset=AM_X0]) + t * Int(own[unsafe_offset=AM_X0_STRIDE])), p.tape_of(s, ASKED_OBJECTIVE),
        p.state_of(s, ASKED_OBJECTIVE), x, x.unsafe_offset(n), x.unsafe_offset(2 * n), own, a, ws,
        a.unsafe_offset(Int(own[unsafe_offset=AM_BLOCK])))
    asked_run_ends(q, s, t, p)
