# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of mojolearn.bandits, and where it runs: `BdBody.unit` is what a turn of a host task and a device thread run
(optimize/word_column.mojo `WordColumn`): `BdHost` across the host's cores, `BdDevice` one GPU thread a unit. The launch and its KIND are chosen at
compile time, so a kernel holds one of these bodies. No allocation, no state."""
from core.d64_words import D64_ZERO
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from bandits.arm_cells import (
    bd_draw, bd_explore, bd_fold, bd_gain, bd_largest, bd_means, bd_mix, bd_prob_back, bd_prob_part, bd_score, bd_soft_back, bd_spike, bd_tally,
    bd_top, bd_unsure, bd_usual, bd_weigh, bd_wrong,
)
from bandits.linear_cells import (
    bd_cross, bd_factor, bd_gram, bd_inverse, bd_less, bd_linear, bd_linear_back, bd_logit, bd_lower, bd_place, bd_pull, bd_radius, bd_reward_back,
    bd_right, bd_schur, bd_start, bd_step, bd_upper,
)
from bandits.value_cells import (
    bd_before, bd_error, bd_gap, bd_gap_back, bd_gap_part, bd_pairs, bd_residual, bd_running, bd_runsum, bd_term, bd_term_back, bd_value,
)
from bandits.words import (
    BC_BEFORE, BC_COPY, BC_CROSS, BC_DRAW, BC_ERROR, BC_EXPLORE, BC_FACTOR, BC_FOLD, BC_GAIN, BC_GAP, BC_GAP_BACK, BC_GAP_PART, BC_GRAM, BC_INVERSE,
    BC_LARGEST, BC_LESS, BC_LINEAR, BC_LINEAR_BACK, BC_LOGIT, BC_LOWER, BC_MEANS, BC_MIX, BC_PAIRS, BC_PLACE, BC_PROB_BACK, BC_PROB_PART, BC_PULL,
    BC_RADIUS, BC_RESIDUAL, BC_REWARD_BACK, BC_RIGHT, BC_RUNNING, BC_RUNSUM, BC_SCHUR, BC_SCORE, BC_SOFT_BACK, BC_SPIKE, BC_SPREAD,
    BC_START, BC_STEP, BC_TALLY, BC_TERM, BC_TERM_BACK, BC_TOP,BC_UNSURE, BC_UPPER, BC_USUAL, BC_VALUE, BC_WEIGH, BC_WRONG,
)


struct BdBody(WordBody):
    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        """KIND: of BC_SCORE the policy; of BC_LINEAR and its gradient the form; of BC_GAIN the form; of BC_GRAM and BC_SPIKE 1 for weighted and for
        exploring; of BC_TERM and its gradient the estimator; of BC_REWARD_BACK the form; 0 elsewhere."""
        var w = words
        comptime if CELL == BC_SCORE:
            bd_score[KIND](u, a, w)
        elif CELL == BC_LINEAR:
            bd_linear[KIND](u, a, w, own)
        elif CELL == BC_WEIGH:
            bd_weigh(u, a, w)
        elif CELL == BC_MIX:
            bd_mix(u, a, w)
        elif CELL == BC_LARGEST:
            bd_largest(u, a, w)
        elif CELL == BC_EXPLORE:
            bd_explore(u, a, w)
        elif CELL == BC_DRAW:
            bd_draw(u, a, w)
        elif CELL == BC_SPIKE:
            bd_spike[KIND == 1](u, a, w)
        elif CELL == BC_WRONG:
            bd_wrong(u, a, w)
        elif CELL == BC_UNSURE:
            bd_unsure(u, a, w)
        elif CELL == BC_FOLD:
            bd_fold(u, a, w)
        elif CELL == BC_TALLY:
            bd_tally(u, a, w)
        elif CELL == BC_GAIN:
            bd_gain[KIND](u, a, w)
        elif CELL == BC_USUAL:
            bd_usual(a, w)
        elif CELL == BC_START:
            bd_start(u, a, w)
        elif CELL == BC_PLACE:
            bd_place(u, a, w)
        elif CELL == BC_GRAM:
            bd_gram[KIND == 1](u, a, w)
        elif CELL == BC_FACTOR:
            bd_factor(u, a, w)
        elif CELL == BC_INVERSE:
            bd_inverse(u, a, w)
        elif CELL == BC_CROSS:
            bd_cross(u, a, w)
        elif CELL == BC_SCHUR:
            bd_schur(u, a, w)
        elif CELL == BC_LOWER:
            bd_lower(u, a, w)
        elif CELL == BC_UPPER:
            bd_upper(u, a, w)
        elif CELL == BC_LESS:
            bd_less(u, a, w)
        elif CELL == BC_LOGIT:
            bd_logit(u, a, w)
        elif CELL == BC_RADIUS:
            bd_radius(u, a, w)
        elif CELL == BC_PULL:
            bd_pull(u, a, w)
        elif CELL == BC_STEP:
            bd_step(u, a, w)
        elif CELL == BC_RIGHT:
            bd_right(u, a, w)
        elif CELL == BC_REWARD_BACK:
            bd_reward_back[KIND](u, a, w)
        elif CELL == BC_SPREAD:
            # the number at i0 + round where arm u % i3 is the one taken in the round, at i1 + round, else 0, to i2 + u
            var round = u // a.i3
            w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i0 + round] if Int(w[unsafe_offset=a.i1 + round]) == u - round * a.i3 else D64_ZERO
        elif CELL == BC_COPY:
            # number u at i1 to i0, or 0 where i1 is 0
            w[unsafe_offset=a.i0 + u] = w[unsafe_offset=a.i1 + u] if a.i1 != 0 else D64_ZERO
        elif CELL == BC_LINEAR_BACK:
            bd_linear_back[KIND](u, a, w, own)
        elif CELL == BC_MEANS:
            bd_means(u, a, w)
        elif CELL == BC_TOP:
            bd_top(a, w)
        elif CELL == BC_TERM:
            bd_term[KIND](u, a, w)
        elif CELL == BC_PAIRS:
            bd_pairs(u, a, w)
        elif CELL == BC_VALUE:
            bd_value(a, w)
        elif CELL == BC_RESIDUAL:
            bd_residual(u, a, w)
        elif CELL == BC_ERROR:
            bd_error(a, w)
        elif CELL == BC_TERM_BACK:
            bd_term_back[KIND](u, a, w)
        elif CELL == BC_GAP:
            bd_gap(u, a, w)
        elif CELL == BC_RUNSUM:
            bd_runsum(u, a, w)
        elif CELL == BC_BEFORE:
            bd_before(u, a, w)
        elif CELL == BC_RUNNING:
            bd_running(u, a, w)
        elif CELL == BC_GAP_BACK:
            bd_gap_back(u, a, w)
        elif CELL == BC_GAP_PART:
            bd_gap_part(u, a, w)
        elif CELL == BC_SOFT_BACK:
            bd_soft_back(u, a, w)
        elif CELL == BC_PROB_PART:
            bd_prob_part(u, a, w)
        elif CELL == BC_PROB_BACK:
            bd_prob_back(a, w)


comptime BdHost = WordHost[BdBody]
comptime BdDevice = WordDevice[BdBody]
