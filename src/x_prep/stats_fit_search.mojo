# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FITS' SEARCH (out of x_prep/stats_fit_entry.mojo unchanged, lane w1434, 2027-01-01; that file's module note, THE SEARCH, says what
it is): scipy.optimize.fmin from a parameter row, its rounds stages of prep programs. The law is a number here, the op word of the
stages that read it, so this file compiles no law: stats.fit (x_prep/stats_fit_bounds_entry.mojo) searches with it in a library that
holds none, and the distributions' own fits (x_prep/stats_fit_entry.mojo) in theirs.

Once per call. No state."""
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, deq, dfrom_int, dlt
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnIntPtr
from core.prep_stage_words import SX_CENSORED
from x_prep.fn_prog_run import fn_prog_run_kept, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_fit import SF_MAP, SF_PUT, SF_SEARCH_STEP, SFM_SHIFT
from x_prep.stats_ktests import SK_AD_REC, SK_BLOCK, SK_DIST, SK_DIST_SPACING
from x_prep.stats_measures_entry import _read_d, _words
from x_prep.stats_nulls_run import sorted_lines64
from x_prep.stats_search_step import (
    SEARCH_RISE, SF_SEARCH_HEAD, SFS_ENDED, sf_search_places, sf_search_points, sf_search_rows_at, sf_search_state,
)

#: iterations of a search in one program (its data go up once a program; rounds after its end return at once)
comptime SEARCH_ROUNDS = 64
#: scipy.optimize.fmin's evaluations a free parameter
comptime SEARCH_LIMIT = 200


struct SearchLeaves(Copyable, Movable):
    """What a search's programs leave on the device (audit w1303): the slots of the estimates (none: nothing), and of each estimate the free
    parameter whose vertex word it is, or -1 and its held value."""
    var left: List[Int]
    var which: List[Int]
    var values: List[D64]

    def __init__(out self):
        self.left = List[Int]()
        self.which = List[Int]()
        self.values = List[D64]()

    def __init__(out self, left: List[Int], order: List[Int], free: List[Int], row: List[D64]):
        """`order` and `free`: the estimates' and the free parameters' words of the parameter row `row`."""
        self.left = left.copy()
        self.which = List[Int]()
        self.values = List[D64]()
        for k in range(len(left)):  # small-loop(the estimates)
            var at = -1
            for j in range(len(free)):  # small-loop(the free parameters)
                if free[j] == order[k]:
                    at = j
            self.which.append(at)
            self.values.append(row[order[k]])

    def put(self, mut prog: EncProgram, state: Int) -> List[Int]:
        """The stages that place the best vertex of the search's state at `state`, and what is held, in the regions which the run copies into
        the slots: a program that is not the search's last leaves what the next one writes over."""
        var kept = List[Int]()
        for k in range(len(self.left)):  # small-loop(the estimates; none of a host sample)
            var src = state + 2 * (SF_SEARCH_HEAD + 1 + self.which[k])
            if self.which[k] < 0:
                var held: List[D64] = [self.values[k]]
                src = _words(prog, held)
            var to = prog.alloc(2)
            prep_program_stage(prog.program, SF_PUT, 1, src, to)
            kept.append(to)
            kept.append(2)
            kept.append(self.left[k])
        return kept^


def _censored_program(d: Int, rows: Int, n: Int, given: List[D64], free: Int, places: Int, wide: Int, leaves: SearchLeaves) raises -> List[D64]:
    """(lane w805) `_search_program` over CensoredData's n rows (low, high): the rows widened, and each round's blocks the
    censored log likelihood's, which holds its own log(scale) (0 values for the step's). A trial point's parameter row is `wide`
    words, as `_search_program`'s (lane w815's merge: six with a fourth shape; the block reads the same count, at compile time)."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [rows]
    var xo = enc_input(prog, 2 * n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var plain: List[D64] = [D64_ZERO, D64_ONE]
    var placed = _words(prog, plain)
    var first = _words(prog, given)
    var words = len(given)
    var points = sf_search_points(free)
    var state = prog.work(2 * words)
    var row_words = state + 2 * sf_search_rows_at(free)
    var v = prog.work(4 * n)
    var rec = prog.work(2 * SK_AD_REC * nb * points)
    prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, (2 * n + SK_BLOCK - 1) // SK_BLOCK, xo, 2 * n, v, placed)
    prep_program_stage(prog.program, SF_PUT, words, first, state)
    for _ in range(SEARCH_ROUNDS):  # driver-loop: over the search's iterations
        prep_program_stage(prog.program, SX_CENSORED + d, nb * points, v, n, 0, nb, row_words, rec)
        prep_program_stage(prog.program, SF_SEARCH_STEP, 1, 0, nb, rec, state, free, places, SEARCH_LIMIT * free, wide)
    var kept = prog.alloc(2 * words)
    prep_program_stage(prog.program, SF_PUT, words, state, kept)
    var stay = leaves.put(prog, state)
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), stay)
    var answer = List[D64](capacity=words)
    for k in range(words):  # small-loop(the state's words: at most 100)
        answer.append(_read_d(ran.address(), kept + 2 * k))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return answer^


def _search_program(d: Int, a: FnIntPtr, n: Int, given: List[D64], free: Int, places: Int, wide: Int, kind: Int,
                    leaves: SearchLeaves) raises -> List[D64]:
    """The search's state (x_prep/stats_fit.mojo THE SEARCH'S STATE) after SEARCH_ROUNDS more iterations: the sample widened
    once (and sorted for the spacings), then a round is the blocks of every trial point (its parameter row `wide` words) and one
    step."""
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n, 0)
    var nb = (n + SK_BLOCK - 1) // SK_BLOCK
    var plain: List[D64] = [D64_ZERO, D64_ONE]
    var placed = _words(prog, plain)
    var first = _words(prog, given)
    var words = len(given)
    var points = sf_search_points(free)
    var state = prog.work(2 * words)
    var rows = state + 2 * sf_search_rows_at(free)
    var v = prog.work(2 * n)
    var rec = prog.work(2 * SK_AD_REC * nb * points)
    prep_program_stage(prog.program, SF_MAP + SFM_SHIFT, nb, xo, n, v, placed)
    prep_program_stage(prog.program, SF_PUT, words, first, state)
    var scaled = n  # (a density's sum lacks n log(scale); a distribution function's has no such term)
    if kind == SK_DIST_SPACING:
        v = sorted_lines64(prog, v, n, 1)
        scaled = 0
    for _ in range(SEARCH_ROUNDS):  # driver-loop: over the search's iterations
        prep_program_stage(prog.program, SK_DIST + d, nb * points, v, n, 0, nb, rows, rec, kind)
        prep_program_stage(prog.program, SF_SEARCH_STEP, 1, scaled, nb, rec, state, free, places, SEARCH_LIMIT * free, wide)
    var kept = prog.alloc(2 * words)
    prep_program_stage(prog.program, SF_PUT, words, state, kept)
    var stay = leaves.put(prog, state)
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), stay)
    var answer = List[D64](capacity=words)
    for k in range(words):  # small-loop(the state's words: at most 100)
        answer.append(_read_d(ran.address(), kept + 2 * k))
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    return answer^


def searched_row(d: Int, a: FnIntPtr, n: Int, mut row: List[D64], free: List[Int], kind: Int) raises -> Bool:
    """`walked_row` for another function's search (stats.fit: x_prep/stats_fit_bounds_entry.mojo), which reads its answer on the host."""
    return walked_row(d, a, n, row, free, kind, 0, SearchLeaves())


def walked_row(d: Int, a: FnIntPtr, n: Int, mut row: List[D64], free: List[Int], kind: Int, rows: Int, leaves: SearchLeaves) raises -> Bool:
    """scipy.optimize.fmin from the parameter row over its words `free`, on the penalized negative log likelihood (SK_DIST_NLL) or the
    penalized sum of the log spacings (SK_DIST_SPACING: lane w810, stats.fit); the row where it ends, False where no point had a
    finite value. `rows`, when not 0 (lane w805; the likelihood alone): the address of CensoredData's n rows, whose censored
    likelihood each program then sums in the place of the sample's (one compare a program, none in a block)."""
    var count = len(free)
    var places = sf_search_places(free)
    var wide = len(row)  # (six words with a fourth shape, else five)
    var state = sf_search_state(row, free, SEARCH_RISE)
    while not deq(state[0], dfrom_int(SFS_ENDED)):  # driver-loop: over the programs (each iteration evaluates a point: at most 19)
        if rows != 0:
            state = _censored_program(d, rows, n, state, count, places, wide, leaves)
            continue
        state = _search_program(d, a, n, state, count, places, wide, kind, leaves)
    if not dlt(state[SF_SEARCH_HEAD], D64_INF):
        return False
    for j in range(count):  # small-loop(over the free parameters)
        row[free[j]] = state[SF_SEARCH_HEAD + 1 + j]
    return True
