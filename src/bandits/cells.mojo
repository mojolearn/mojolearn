# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of mojolearn.bandits, and where it runs: `BdBody.unit` is what a turn of a host task and a device thread run
(optimize/word_column.mojo `WordColumn`): `BdHost` across the host's cores, `BdDevice` one GPU thread a unit. The launch and its KIND are chosen at
compile time, so a kernel holds one of these bodies. No allocation, no state."""
from core.d64_words import D64_ZERO
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from bandits.arm_cells import (
    bd_advice_back, bd_advise, bd_arm_back, bd_beta_back, bd_draw, bd_explore, bd_fold, bd_gain, bd_largest, bd_lean, bd_lean_back, bd_means, bd_mix, bd_odds_back,
    bd_prob_back, bd_prob_part, bd_score, bd_soft_back, bd_spike, bd_tally, bd_told_back, bd_top, bd_unsure, bd_usual, bd_weigh, bd_wrong,
)
from bandits.linear_cells import (
    bd_cross, bd_factor, bd_gram, bd_inverse, bd_less, bd_linear, bd_linear_back, bd_logit, bd_lower, bd_place, bd_pull, bd_radius, bd_reward_back,
    bd_right, bd_schur, bd_start, bd_step, bd_upper,
)
from bandits.pull_cells import (
    bd_bent, bd_cross_back, bd_curve_back, bd_gram_back, bd_half, bd_inverse_back, bd_logit_back, bd_record_back, bd_round_back, bd_shared_back,
    bd_slopes, bd_state_back, bd_times, bd_width_back,
)
from bandits.along_cells import bd_along_most, bd_along_move, bd_along_slope, bd_along_step, bd_along_taken
from bandits.thompson_cells import bd_chance, bd_chance_back, bd_chance_held, bd_chance_held_back, bd_law, bd_law_shared
from bandits.value_cells import (
    bd_before, bd_error, bd_gap, bd_gap_back, bd_gap_part, bd_pairs, bd_residual, bd_running, bd_runsum, bd_term, bd_term_back, bd_value,
)
from bandits.words import (
    BC_ADVICE_BACK, BC_ADVISE, BC_ARM_BACK, BC_BEFORE, BC_BENT, BC_BETA_BACK, BC_COPY, BC_CROSS, BC_CROSS_BACK, BC_CURVE_BACK, BC_DRAW, BC_ERROR, BC_EXPLORE,
    BC_FACTOR, BC_FOLD, BC_GAIN, BC_GAP, BC_GAP_BACK, BC_GAP_PART, BC_GRAM, BC_GRAM_BACK, BC_HALF, BC_INVERSE, BC_INVERSE_BACK, BC_LARGEST, BC_LEAN,
    BC_LEAN_BACK, BC_LESS, BC_LINEAR, BC_LINEAR_BACK, BC_LOGIT, BC_LOGIT_BACK, BC_LOWER, BC_MEANS, BC_MIX, BC_ODDS_BACK, BC_PAIRS, BC_PLACE,
    BC_PROB_BACK, BC_PROB_PART, BC_PULL, BC_RADIUS, BC_RECORD_BACK, BC_RESIDUAL, BC_REWARD_BACK, BC_RIGHT, BC_ROUND_BACK, BC_RUNNING, BC_RUNSUM,
    BC_SCHUR, BC_SCORE, BC_SHARED_BACK, BC_SLOPES, BC_SOFT_BACK, BC_SPIKE, BC_START, BC_STATE_BACK, BC_STEP, BC_TALLY, BC_TERM, BC_TERM_BACK, BC_TIMES,
    BC_ALONG_MOST, BC_ALONG_MOVE, BC_ALONG_SLOPE, BC_ALONG_STEP, BC_ALONG_TAKEN, BC_CHANCE, BC_CHANCE_BACK, BC_CHANCE_HELD, BC_CHANCE_HELD_BACK, BC_LAW, BC_LAW_SHARED, BC_TOLD_BACK, BC_TOP, BC_UNSURE, BC_UPPER, BC_USUAL, BC_VALUE, BC_WEIGH, BC_WIDTH_BACK, BC_WRONG,
)


struct BdBody(WordBody):
    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        """KIND: of BC_SCORE, BC_LAW and BC_ARM_BACK the policy; of BC_CHANCE and BC_CHANCE_BACK 1 for Beta draws; of BC_LINEAR and its gradients the form; of BC_GAIN,
        BC_ADVISE and theirs the form; of BC_GRAM, BC_SPIKE and BC_STATE_BACK 1 for weighted, for exploring and for logistic; of BC_TERM and its
        gradient the estimator; of BC_REWARD_BACK the form; of the BC_ALONG_* what the argument is (AL_*); 0 elsewhere."""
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
        elif CELL == BC_LAW:
            bd_law[KIND](u, a, w, own)
        elif CELL == BC_CHANCE:
            bd_chance[KIND == 1](u, a, w)
        elif CELL == BC_CHANCE_BACK:
            bd_chance_back[KIND == 1](u, a, w)
        elif CELL == BC_ALONG_MOST:
            bd_along_most[KIND](u, a, w)
        elif CELL == BC_ALONG_STEP:
            bd_along_step[KIND](u, a, w, own)
        elif CELL == BC_ALONG_MOVE:
            bd_along_move[KIND](u, a, w)
        elif CELL == BC_ALONG_SLOPE:
            bd_along_slope(u, a, w)
        elif CELL == BC_ALONG_TAKEN:
            bd_along_taken[KIND == 1](u, a, w)
        elif CELL == BC_CHANCE_HELD_BACK:
            bd_chance_held_back(u, a, w, own)
        elif CELL == BC_LAW_SHARED:
            bd_law_shared(u, a, w, own)
        elif CELL == BC_CHANCE_HELD:
            bd_chance_held(u, a, w, own)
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
        elif CELL == BC_ADVISE:
            bd_advise[KIND](u, a, w)
        elif CELL == BC_LEAN:
            bd_lean(u, a, w)
        elif CELL == BC_ARM_BACK:
            bd_arm_back[KIND](u, a, w)
        elif CELL == BC_BETA_BACK:
            bd_beta_back(u, a, w)
        elif CELL == BC_ADVICE_BACK:
            bd_advice_back(u, a, w)
        elif CELL == BC_ODDS_BACK:
            bd_odds_back[KIND](u, a, w)
        elif CELL == BC_TOLD_BACK:
            bd_told_back[KIND](u, a, w)
        elif CELL == BC_LEAN_BACK:
            bd_lean_back(a, w)
        elif CELL == BC_WIDTH_BACK:
            bd_width_back[KIND](u, a, w)
        elif CELL == BC_RECORD_BACK:
            bd_record_back[KIND](u, a, w)
        elif CELL == BC_SHARED_BACK:
            bd_shared_back[KIND](u, a, w)
        elif CELL == BC_HALF:
            bd_half(u, a, w)
        elif CELL == BC_TIMES:
            bd_times(u, a, w)
        elif CELL == BC_BENT:
            bd_bent(u, a, w)
        elif CELL == BC_CROSS_BACK:
            bd_cross_back(u, a, w)
        elif CELL == BC_INVERSE_BACK:
            bd_inverse_back(u, a, w)
        elif CELL == BC_GRAM_BACK:
            bd_gram_back(u, a, w)
        elif CELL == BC_ROUND_BACK:
            bd_round_back(u, a, w)
        elif CELL == BC_CURVE_BACK:
            bd_curve_back(u, a, w)
        elif CELL == BC_SLOPES:
            bd_slopes(u, a, w)
        elif CELL == BC_LOGIT_BACK:
            bd_logit_back(u, a, w)
        elif CELL == BC_STATE_BACK:
            bd_state_back[KIND == 1](u, a, w)
        elif CELL == BC_COPY:
            # number u of those at i1, i2 places apart (0: side by side), to i0, or 0 where i1 is 0
            w[unsafe_offset=a.i0 + u] = w[unsafe_offset=a.i1 + u * max(a.i2, 1)] if a.i1 != 0 else D64_ZERO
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
