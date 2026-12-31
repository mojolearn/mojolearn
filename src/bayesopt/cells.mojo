# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of mojolearn.bayesopt: `bo_cell` is what a turn of a host task and a device thread run (bayesopt/host_run.mojo, device.mojo);
the launch is chosen at compile time, so a kernel holds one of these bodies. BC_DESCEND is one run of the library's bounded L-BFGS-B
(optimize/min_body.mojo) in its asking form: the search goes on from its last saved iteration and stops at the first point it has no answer for
(usermodel/asked.mojo), which the launches after it evaluate, all searches in one. No allocation, no state."""
from core.d64_words import dfrom_f32, dmul
from optimize.linalg_body import PF, PI
from optimize.min_body import opt_min_problem
from optimize.quad_words import QuadArgs
from randstreams.qmc import QmcWP
from bayesopt.acq_cells import (
    bo_asked, bo_back, bo_blocks, bo_chosen, bo_cross, bo_jitter, bo_moments, bo_normal, bo_pull, bo_raw, bo_reference, bo_seeded, bo_solve, bo_spread, bo_told, bo_turn, bo_value,
)
from bayesopt.fit_cells import (
    bo_alpha, bo_answer, bo_factor, bo_fold, bo_gram, bo_incumbent, bo_inverse, bo_outcome, bo_range, bo_slope, bo_stand, bo_store, bo_theta, bo_unit,
    bo_white,
)
from bayesopt.kernel import BW
from bayesopt.words import (
    AK_COUNT, BC_ALPHA, BC_ANSWER, BC_ASKED, BC_BACK, BC_BLOCKS, BC_CHOSEN, BC_CROSS, BC_DESCEND, BC_FACTOR, BC_FOLD, BC_GRAM, BC_INCUMBENT, BC_INVERSE,
    BC_JITTER, BC_MOMENTS, BC_NORMAL, BC_OUTCOME, BC_PULL, BC_RANGE, BC_RAW, BC_REFERENCE, BC_SEEDED, BC_SLOPE, BC_SOLVE, BC_SPREAD, BC_STAND, BC_STORE,
    BC_TAKEN, BC_THETA, BC_TOLD, BC_TURN, BC_UNIT, BC_VALUE, BC_WEIGHED, BC_WHITE,
)


@always_inline
def bo_cell[CELL: Int, KIND: Int](u: Int, a: QuadArgs, w: BW, s: PF, q: PI, table: QmcWP, scr: BW, one: PF):
    """Unit u of the launch CELL: w the column's 64-bit words, s its float32 ones, q its integers, table the Sobol words; scr and one the unit's own.
    KIND: the acquisition function of BC_REFERENCE (0 elsewhere)."""
    comptime if CELL == BC_RANGE:
        bo_range(u, w)
    elif CELL == BC_STAND:
        bo_stand(u, w)
    elif CELL == BC_UNIT:
        bo_unit(u, a, w)
    elif CELL == BC_OUTCOME:
        bo_outcome(u, a, w)
    elif CELL == BC_THETA:
        bo_theta(u, a, w, s)
    elif CELL == BC_GRAM:
        bo_gram(u, w)
    elif CELL == BC_FACTOR:
        bo_factor(u, a, w)
    elif CELL == BC_INVERSE:
        bo_inverse(u, w)
    elif CELL == BC_WHITE:
        bo_white(u, w)
    elif CELL == BC_FOLD:
        bo_fold(u, w)
    elif CELL == BC_ALPHA:
        bo_alpha(u, w)
    elif CELL == BC_SLOPE:
        bo_slope(u, w)
    elif CELL == BC_ANSWER:
        bo_answer(u, a, w, s)
    elif CELL == BC_STORE:
        bo_store(u, w)
    elif CELL == BC_CROSS:
        bo_cross(u, w)
    elif CELL == BC_SOLVE:
        bo_solve(u, w)
    elif CELL == BC_BACK:
        bo_back(u, w)
    elif CELL == BC_MOMENTS:
        bo_moments(u, w)
    elif CELL == BC_PULL:
        bo_pull(u, w)
    elif CELL == BC_NORMAL:
        bo_normal(u, a, w, table)
    elif CELL == BC_REFERENCE:
        bo_reference[KIND](u, w, scr)
    elif CELL == BC_RAW:
        bo_raw(u, a, w, table)
    elif CELL == BC_ASKED:
        bo_asked(u, a, w, s)
    elif CELL == BC_TOLD:
        bo_told(u, a, w, s)
    elif CELL == BC_CHOSEN:
        bo_chosen(u, a, w, s)
    elif CELL == BC_TAKEN:
        w[unsafe_offset=a.i1 + u] = dfrom_f32(s[unsafe_offset=a.i0 + u])
    elif CELL == BC_INCUMBENT:
        bo_incumbent(a, w)
    elif CELL == BC_SPREAD:
        bo_spread(u, a, w)
    elif CELL == BC_SEEDED:
        bo_seeded(u, a, w)
    elif CELL == BC_JITTER:
        bo_jitter(u, a, w)
    elif CELL == BC_TURN:
        bo_turn(u, a, w)
    elif CELL == BC_BLOCKS:
        bo_blocks(u, a, w)
    elif CELL == BC_WEIGHED:
        w[unsafe_offset=a.i0 + u] = dmul(w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i1 + u // a.i2])
    elif CELL == BC_DESCEND:
        # i0 the starts, i1 the tapes, i2 the states, i3 x, i4 the gradients, i5 the info rows, i6 the bounds, i7 the settings
        opt_min_problem[True](u, s.unsafe_offset(a.i0), s.unsafe_offset(a.i1), s.unsafe_offset(a.i2), s.unsafe_offset(a.i3), s.unsafe_offset(a.i4),
                              s.unsafe_offset(a.i5), q, s.unsafe_offset(a.i7), one, s.unsafe_offset(a.i6))
    elif CELL >= BC_VALUE and CELL < BC_VALUE + AK_COUNT:
        bo_value[CELL - BC_VALUE](u, w, scr)
