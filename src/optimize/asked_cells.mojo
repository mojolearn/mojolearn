# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE RUN OF A SOLVE WHOSE PROGRAMS CALL THE LIBRARY, a problem a unit (lane w1254, 2026-12-31; usermodel/asked.mojo is the
mechanism, optimize/asked_search.mojo the rounds that launch these units and answer what they leave pending).

THE WORDS. `q` begins with the AK_* words below, then the family's own words as its other unit reads them; `a` is the
family's own. `s` holds the family's answers from its first word on, then for the whole solve:
    heads    a problem behind another, the first AS_POINT + 2 n words of each of its programs' states, as the run left them:
             what the rounds read
    states   a problem behind another: the state of program 0 with the arrays its body saves behind it, then those of the
             other programs (`ask_state_words` of no saved array)
    tapes    a problem behind another: a tape a program that is asked, each with room for AK_ROWS rows
The programs of a problem are its objective, its equalities, its inequalities, in this order.

CARE: nothing here is compiled into a kernel that runs a program by the point evaluator. No launch, no allocation, no
module state."""
from optimize.linalg_body import PF, PI
from optimize.method_problem import opt_min_method_problem, opt_method_matrix_words
from optimize.words import MW_LEN, XI_LEN
from usermodel.asked import AS_POINT

comptime AK_PROGRAMS = 0     # the states a problem has
comptime AK_N = 1            # the variables: a point's words
comptime AK_ON = 2           # bit k: program k is asked (its tape is read)
comptime AK_HEADS = 3        # where they stand in `s`, and the words of a problem's where they are not the heads'
comptime AK_STATES = 4
comptime AK_STATE_WORDS = 5
comptime AK_FIRST = 6        # the words of program 0's state, its saved arrays among them
comptime AK_TAPES = 7
comptime AK_TAPE_WORDS = 8
comptime AK_TAPE_AT = 9      # three words: where program k's tape begins among the problem's
comptime AK_LEN = 12

# ---- operation 5's words behind them: optimize/words.mojo MW_*, then where the rest stands in `a`, whose first words are the
# method's floats (XF_*)
comptime AM_X0 = MW_LEN      # the starts, n words each
comptime AM_X0_STRIDE = MW_LEN + 1
comptime AM_BLOCK = MW_LEN + 2
comptime AM_START = MW_LEN + 3   # the caller's hess_inv0 or direc (MW_START)
comptime AM_COUNT = MW_LEN + 4   # the problems of the call
comptime AM_LEN = MW_LEN + 5
# ---- its answers: every x (n words a problem), every gradient (n), every info row (XI_LEN), every matrix


@always_inline
def asked_head_words(n: Int) -> Int:
    return AS_POINT + 2 * n


@always_inline
def asked_state(q: PI, s: PF, t: Int, k: Int) -> PF:
    """The ask state of program k of problem t."""
    var at = Int(q[unsafe_offset=AK_STATES]) + t * Int(q[unsafe_offset=AK_STATE_WORDS])
    if k > 0:
        at += Int(q[unsafe_offset=AK_FIRST]) + (k - 1) * asked_head_words(Int(q[unsafe_offset=AK_N]))
    return s.unsafe_offset(at)


@always_inline
def asked_tape(q: PI, s: PF, t: Int, k: Int) -> PF:
    """The tape of program k of problem t (of one that is not asked: words nothing reads)."""
    return s.unsafe_offset(Int(q[unsafe_offset=AK_TAPES]) + t * Int(q[unsafe_offset=AK_TAPE_WORDS])
                           + Int(q[unsafe_offset=AK_TAPE_AT + k]))


@always_inline
def asked_on(q: PI, k: Int) -> Bool:
    return (Int(q[unsafe_offset=AK_ON]) >> k) & 1 != 0


@always_inline
def asked_run_ends(q: PI, s: PF, t: Int):
    """What problem t's run left in its states, into the heads."""
    var words = asked_head_words(Int(q[unsafe_offset=AK_N]))
    var programs = Int(q[unsafe_offset=AK_PROGRAMS])
    var heads = s.unsafe_offset(Int(q[unsafe_offset=AK_HEADS]) + t * programs * words)
    for k in range(programs):  # small-loop(a problem's programs: at most three)
        var state = asked_state(q, s, t, k)
        for e in range(words):  # small-loop(the ask words and a point)
            heads[unsafe_offset=k * words + e] = state[unsafe_offset=e]


@always_inline
def asked_method_unit[METHOD: Int](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Problem t by METHOD (operation 5's codes, but for trust-constr), its objective a program that calls the library:
    optimize/method_problem.mojo's one entry, which every other caller of the method runs."""
    var own = q.unsafe_offset(AK_LEN)
    var n = Int(q[unsafe_offset=AK_N])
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
        0, a.unsafe_offset(Int(own[unsafe_offset=AM_X0]) + t * Int(own[unsafe_offset=AM_X0_STRIDE])), asked_tape(q, s, t, 0),
        asked_state(q, s, t, 0), s.unsafe_offset(t * n), gradients.unsafe_offset(t * n), rows.unsafe_offset(t * XI_LEN), matrix,
        own, a, ws, a.unsafe_offset(Int(own[unsafe_offset=AM_BLOCK])))
    asked_run_ends(q, s, t)
