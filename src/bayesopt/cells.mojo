# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of mojolearn.bayesopt: `bo_cell` is what a turn of a host task and a device thread run (bayesopt/column.mojo);
the launch is chosen at compile time, so a kernel holds one of these bodies. BC_DESCEND is one run of the library's bounded L-BFGS-B
(optimize/min_body.mojo) in its asking form: the search goes on from its last saved iteration and stops at the first point it has no answer for
(usermodel/asked.mojo), which the launches after it evaluate, all searches in one. No allocation, no state."""
from core.d64_words import dfrom_f32, dmul
from optimize.linalg_body import PF, PI
from optimize.min_body import opt_min_problem
from optimize.quad_words import QuadArgs
from randstreams.qmc import QmcWP
from bayesopt.acq_cells import (
    bo_asked, bo_blocks, bo_chosen, bo_cross, bo_front_drawn, bo_jitter, bo_kbar, bo_moments, bo_normal, bo_pick, bo_pull, bo_raw, bo_reference, bo_seeded, bo_solve,
    bo_spread, bo_told, bo_turn, bo_value, bo_vbar,
)
from bayesopt.fit_cells import (
    bo_alpha, bo_answer, bo_factor, bo_fold, bo_gram, bo_incumbent, bo_inverse, bo_outcome, bo_range, bo_slope, bo_stand, bo_store, bo_theta, bo_unit,
    bo_white, bw,
)
from bayesopt.fit_pull_cells import (
    fp_box, fp_join, fp_kbar, fp_low, fp_mean, fp_next, fp_noise, fp_outcomes, fp_row, fp_sum, fp_x, fp_y,
)
from bayesopt.kernel import BW
from bayesopt.model_pull_cells import (
    bo_clear, bo_even, bo_factor_bar, bo_front_bar, bo_front_head, bo_front_rows, bo_front_sample, bo_front_x, bo_left, bo_model_bar, bo_noised,
    bo_parts, bo_phi, bo_right, bo_seeds,
)
from bayesopt.point_cells import bo_avoided, bo_best, bo_gather, bo_kept, bo_scatter, bo_tally
from bayesopt.volume_cells import bo_ascend, bo_boxes, bo_cut, bo_scaled, bo_waiting
from bayesopt.words import (
    AK_COUNT, BC_ALPHA, BC_ANSWER, BC_ASCEND, BC_BOXES, BC_CUT, BC_DRAWN, BC_SCALED, BC_WAITING, W_F, W_GOALS, W_M, BC_ASKED, BC_AVOIDED, BC_BEST, BC_BLOCKS, BC_TALLY, BC_GATHER, BC_KEPT, BC_SCATTER, BC_CHOSEN, BC_CLEAR, BC_CROSS, BC_DESCEND, BC_EVEN, BC_FACTOR, BC_FACTOR_BAR, BC_FOLD,
    BC_FP_BOX, BC_FP_JOIN, BC_FP_KBAR, BC_FP_LOW, BC_FP_MEAN, BC_FP_NEXT, BC_FP_NOISE, BC_FP_OUTCOMES, BC_FP_ROW, BC_FP_SUM, BC_FP_X, BC_FP_Y,
    BC_FRONT_BAR, BC_FRONT_HEAD, BC_FRONT_ROWS, BC_FRONT_SAMPLE, BC_FRONT_X, BC_GRAM, BC_INCUMBENT, BC_INVERSE, BC_JITTER, BC_KBAR, BC_LEFT,
    BC_MODEL_ROW, BC_MOMENTS, BC_NOISED, BC_NORMAL, BC_OUTCOME, BC_PARTS, BC_PHI, BC_PICK, BC_PULL, BC_RANGE, BC_RAW, BC_REFERENCE, BC_RIGHT,
    BC_SEEDED, BC_SEEDS, BC_SLOPE, BC_SOLVE, BC_SPREAD, BC_STAND, BC_STORE, BC_TAKEN, BC_THETA, BC_TOLD, BC_TURN, BC_UNIT, BC_VALUE, BC_VBAR,
    BC_WEIGHED, BC_WHITE,
)


@always_inline
def bo_cell[CELL: Int, KIND: Int](u: Int, a: QuadArgs, w: BW, s: PF, q: PI, table: QmcWP, scr: BW, one: PF):
    """Unit u of the launch CELL: w the column's 64-bit words, s its float32 ones, q its integers, table the Sobol words; scr and one the unit's own.
    KIND: the acquisition function of BC_REFERENCE and BC_PICK; of BC_VALUE 1 for the gradients in the whole array; of BC_BEST 1 for the best of the
    runs' best (0 elsewhere)."""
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
    elif CELL == BC_VBAR:
        bo_vbar(u, a, w)
    elif CELL == BC_KBAR:
        bo_kbar(u, w)
    elif CELL == BC_MOMENTS:
        bo_moments(u, w)
    elif CELL == BC_PULL:
        bo_pull(u, a, w)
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
        bo_value[CELL - BC_VALUE, KIND == 1](u, w, scr)
    elif CELL == BC_CLEAR:
        bo_clear(u, a, w)
    elif CELL == BC_NOISED:
        bo_noised(u, a, w)
    elif CELL == BC_SEEDS:
        bo_seeds(u, a, w)
    elif CELL == BC_PARTS:
        bo_parts(u, w)
    elif CELL == BC_MODEL_ROW:
        bo_model_bar(u, w)
    elif CELL == BC_FRONT_ROWS:
        bo_front_rows(u, w)
    elif CELL == BC_FRONT_BAR:
        bo_front_bar(u, a, w)
    elif CELL == BC_FRONT_X:
        bo_front_x(u, a, w)
    elif CELL == BC_FRONT_SAMPLE:
        bo_front_sample(u, a, w)
    elif CELL == BC_FRONT_HEAD:
        bo_front_head(a, w)
    elif CELL == BC_PICK:
        bo_pick[KIND](u, a, w, scr)
    elif CELL == BC_FACTOR_BAR:
        bo_factor_bar(u, a, w)
    elif CELL == BC_PHI:
        bo_phi(u, a, w)
    elif CELL == BC_LEFT:
        bo_left(u, a, w)
    elif CELL == BC_RIGHT:
        bo_right(u, a, w)
    elif CELL == BC_EVEN:
        bo_even(u, a, w)
    elif CELL == BC_FP_LOW:
        fp_low(u, w)
    elif CELL == BC_FP_NEXT:
        fp_next(u, w)
    elif CELL == BC_FP_MEAN:
        fp_mean(u, w)
    elif CELL == BC_FP_KBAR:
        fp_kbar(u, a, w)
    elif CELL == BC_FP_ROW:
        fp_row(u, a, w)
    elif CELL == BC_FP_SUM:
        fp_sum(u, a, w)
    elif CELL == BC_FP_JOIN:
        fp_join(u, w)
    elif CELL == BC_FP_BOX:
        fp_box(u, a, w)
    elif CELL == BC_FP_OUTCOMES:
        fp_outcomes(u, w)
    elif CELL == BC_FP_X:
        fp_x(u, a, w)
    elif CELL == BC_FP_Y:
        fp_y(u, a, w)
    elif CELL == BC_FP_NOISE:
        fp_noise(u, a, w)
    elif CELL == BC_KEPT:
        bo_kept(u, a, w)
    elif CELL == BC_GATHER:
        bo_gather(u, a, w)
    elif CELL == BC_SCATTER:
        bo_scatter(u, a, w)
    elif CELL == BC_AVOIDED:
        bo_avoided(u, a, w)
    elif CELL == BC_TALLY:
        bo_tally(u, a, w)
    elif CELL == BC_BEST:
        bo_best[KIND == 1](u, a, w)
    elif CELL == BC_CUT:
        bo_cut(u, a, w)
    elif CELL == BC_DRAWN:
        bo_front_drawn(u, w, bw(w, W_M), bw(w, W_GOALS), bw(w, W_F), w.unsafe_offset(a.i0 + u * bw(w, W_GOALS) * bw(w, W_F)))
    elif CELL == BC_ASCEND:
        bo_ascend(u, a, w)
    elif CELL == BC_BOXES:
        bo_boxes(u, a, w)
    elif CELL == BC_SCALED:
        bo_scaled(u, a, w)
    elif CELL == BC_WAITING:
        bo_waiting(u, w, scr)
