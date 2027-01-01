# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of mojolearn.rl, and where it runs: `RlBody.unit` is what a turn of a host task and a device thread run (optimize/word_column.mojo
`WordColumn`): `RlHost` across the host's cores, `RlDevice` one GPU thread a unit. The launch and its KIND are chosen at compile time, so a kernel holds
one of these bodies. No allocation, no state."""
from core.d64_words import D64_ONE, D64_ZERO
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from rl.agent_cells import (
    rl_actor, rl_alpha, rl_appraise, rl_descend, rl_follow, rl_held, rl_moments, rl_predict, rl_predict_back, rl_prior, rl_roll_gae, rl_rows_kept, rl_sample,
    rl_spread, rl_squares, rl_step, rl_tell, rl_tell_back, rl_top, rl_tree, rl_weights,
)
from rl.asked_cells import (
    ask_act, ask_back, ask_begin, ask_forth, ask_judge_act, ask_judge_take, ask_lay, ask_left, ask_paid, ask_renew, ask_stepped, ask_sum, ask_sweep, ask_take,
)
from rl.env_body import rl_env_back, rl_env_reset, rl_env_step
from rl.table_cells import (
    rl_table_act, rl_table_back, rl_table_best, rl_table_model, rl_table_plan, rl_table_take, rl_table_tell, rl_table_values_back, rl_table_walk,
)
from rl.update_back_cells import (
    rl_back_appraise, rl_back_dots, rl_back_factor, rl_back_sample, rl_back_spread, rl_back_step, rl_back_turn, rl_back_unspread, rl_back_weights,
)
from rl.value_cells import (
    rl_added, rl_clipped_back, rl_clipped_term, rl_costate, rl_deviation, rl_fold, rl_gae, rl_gae_back, rl_improve, rl_mean, rl_most, rl_polyak, rl_q,
    rl_runs_of, rl_share_p, rl_share_pi, rl_share_r, rl_strange, rl_sweep, rl_target, rl_target_back, rl_unsure,
)
from rl.walk_cells import rl_ended, rl_episode, rl_prices, rl_start, rl_through, rl_walk
from rl.words import (
    AK_APG, RC_ACTOR, RC_ADDED, RC_ALPHA, RC_APPRAISE, RC_ASK_ACT, RC_ASK_BACK, RC_ASK_BEGIN, RC_ASK_FORTH, RC_ASK_JUDGE_ACT, RC_ASK_JUDGE_TAKE, RC_ASK_LAY,
    RC_ASK_LEFT, RC_ASK_PAID, RC_ASK_RENEW, RC_ASK_STEPPED, RC_ASK_SUM, RC_ASK_SWEEP, RC_ASK_TAKE, RC_BACK_APPRAISE, RC_BACK_DOTS, RC_BACK_FACTOR,
    RC_BACK_SAMPLE, RC_BACK_SPREAD, RC_BACK_STEP, RC_BACK_TURN, RC_BACK_UNSPREAD, RC_BACK_WEIGHTS, RC_CLIPPED, RC_CLIPPED_BACK, RC_COPY, RC_COSTATE,
    RC_DESCEND, RC_DEVIATION, RC_ENDED, RC_ENV_BACK, RC_ENV_RESET, RC_ENV_STEP, RC_EPISODE, RC_FOLD, RC_FOLLOW, RC_GAE, RC_GAE_BACK, RC_HELD, RC_IMPROVE,
    RC_MEAN, RC_MOMENTS, RC_MOST, RC_POLYAK, RC_PREDICT, RC_PREDICT_BACK, RC_PRICES, RC_PRIOR, RC_Q, RC_ROLL_GAE, RC_ROWS_KEPT, RC_RUNS, RC_SAMPLE,
    RC_SHARE_P, RC_SHARE_PI, RC_SHARE_R, RC_SPREAD, RC_SQUARES, RC_START, RC_STEP, RC_STRANGE, RC_SWEEP, RC_TABLE_ACT, RC_TABLE_BACK, RC_TABLE_BEST,
    RC_TABLE_MODEL, RC_TABLE_PLAN, RC_TABLE_TAKE, RC_TABLE_TELL, RC_TABLE_VALUES_BACK, RC_TABLE_WALK, RC_TARGET, RC_TARGET_BACK, RC_TELL, RC_TELL_BACK,
    RC_THROUGH, RC_THROUGH_JUDGED, RC_TOP, RC_TREE, RC_UNSURE, RC_WALK, RC_WEIGHTS,
)


struct RlBody(WordBody):
    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        """KIND: of RC_SWEEP, RC_COSTATE and the shares the policy's form (SW_*); of RC_GAE and its gradient 1 for the discounted rewards alone; of the
        agents' launches the agent (AK_*); of RC_DESCEND, RC_STEP, RC_ALPHA and RC_BACK_STEP the optimizer (OP_*); of RC_TABLE_TAKE 1 for a unit a cell; 0 elsewhere.
        The programs' plans lie in the words, beside the networks' (rl/env_body.mojo ONE SITE), so `plans` holds nothing."""
        var w = words
        comptime if CELL == RC_COPY:
            # number u at i1 to i0, or, where i1 is 0, 0, or 1 where i2 is
            if a.i1 != 0:
                w[unsafe_offset=a.i0 + u] = w[unsafe_offset=a.i1 + u]
            else:
                w[unsafe_offset=a.i0 + u] = D64_ONE if a.i2 == 1 else D64_ZERO
        elif CELL == RC_RUNS:
            rl_runs_of(u, a, w)
        elif CELL == RC_FOLD:
            rl_fold(u, a, w)
        elif CELL == RC_MOST:
            rl_most(u, a, w)
        elif CELL == RC_ADDED:
            rl_added(u, a, w)
        elif CELL == RC_MEAN:
            rl_mean(a, w)
        elif CELL == RC_DEVIATION:
            rl_deviation(a, w)
        elif CELL == RC_UNSURE:
            rl_unsure(u, a, w)
        elif CELL == RC_STRANGE:
            rl_strange(u, a, w)
        elif CELL == RC_SWEEP:
            rl_sweep[KIND](u, a, w)
        elif CELL == RC_Q:
            rl_q(u, a, w)
        elif CELL == RC_IMPROVE:
            rl_improve(u, a, w)
        elif CELL == RC_COSTATE:
            rl_costate[KIND](u, a, w)
        elif CELL == RC_SHARE_R:
            rl_share_r[KIND](u, a, w)
        elif CELL == RC_SHARE_P:
            rl_share_p[KIND](u, a, w)
        elif CELL == RC_SHARE_PI:
            rl_share_pi(u, a, w)
        elif CELL == RC_GAE:
            rl_gae[KIND == 1](u, a, w)
        elif CELL == RC_GAE_BACK:
            rl_gae_back[KIND == 1](u, a, w)
        elif CELL == RC_TARGET:
            rl_target(u, a, w)
        elif CELL == RC_TARGET_BACK:
            rl_target_back(u, a, w)
        elif CELL == RC_CLIPPED:
            rl_clipped_term(u, a, w)
        elif CELL == RC_CLIPPED_BACK:
            rl_clipped_back(u, a, w)
        elif CELL == RC_POLYAK:
            rl_polyak(u, a, w)
        elif CELL == RC_ENV_RESET:
            rl_env_reset(u, a, w, own)
        elif CELL == RC_ENV_STEP:
            rl_env_step(u, a, w, own)
        elif CELL == RC_ENV_BACK:
            rl_env_back(u, a, w, own)
        elif CELL == RC_TABLE_ACT:
            rl_table_act(u, a, w)
        elif CELL == RC_TABLE_WALK:
            rl_table_walk(a, w)
        elif CELL == RC_TABLE_MODEL:
            rl_table_model(a, w)
        elif CELL == RC_TABLE_PLAN:
            rl_table_plan(u, a, w)
        elif CELL == RC_TABLE_TELL:
            rl_table_tell(u, a, w)
        elif CELL == RC_TABLE_TAKE:
            rl_table_take[KIND == 1](u, a, w)
        elif CELL == RC_TABLE_BEST:
            rl_table_best(u, a, w)
        elif CELL == RC_TABLE_BACK:
            rl_table_back(u, a, w)
        elif CELL == RC_TABLE_VALUES_BACK:
            rl_table_values_back(u, a, w)
        elif CELL == RC_START:
            rl_start(u, a, w, own)
        elif CELL == RC_WALK:
            rl_walk[KIND](u, a, w, own)
        elif CELL == RC_ENDED:
            rl_ended(a, w)
        elif CELL == RC_TELL:
            rl_tell(u, a, w)
        elif CELL == RC_TELL_BACK:
            rl_tell_back(u, a, w)
        elif CELL == RC_ROWS_KEPT:
            rl_rows_kept(u, a, w)
        elif CELL == RC_APPRAISE:
            rl_appraise(u, a, w, own)
        elif CELL == RC_ROLL_GAE:
            rl_roll_gae(u, a, w)
        elif CELL == RC_MOMENTS:
            rl_moments(u, a, w)
        elif CELL == RC_SPREAD:
            rl_spread(a, w)
        elif CELL == RC_TREE:
            rl_tree(u, a, w)
        elif CELL == RC_PRIOR:
            rl_prior(u, a, w)
        elif CELL == RC_TOP:
            rl_top(a, w)
        elif CELL == RC_SAMPLE:
            rl_sample[KIND](u, a, w, own)
        elif CELL == RC_ACTOR:
            rl_actor[KIND](u, a, w, own)
        elif CELL == RC_WEIGHTS:
            rl_weights(u, a, w)
        elif CELL == RC_SQUARES:
            rl_squares(u, a, w)
        elif CELL == RC_HELD:
            rl_held(a, w)
        elif CELL == RC_STEP:
            rl_step[KIND](u, a, w)
        elif CELL == RC_DESCEND:
            rl_descend[KIND](u, a, w)
        elif CELL == RC_ALPHA:
            rl_alpha[KIND](a, w)
        elif CELL == RC_FOLLOW:
            rl_follow(u, a, w)
        elif CELL == RC_PREDICT:
            rl_predict[KIND](u, a, w, own)
        elif CELL == RC_PREDICT_BACK:
            rl_predict_back[KIND](u, a, w, own)
        elif CELL == RC_EPISODE:
            rl_episode[KIND](u, a, w, own)
        elif CELL == RC_PRICES:
            rl_prices(u, a, w)
        elif CELL == RC_THROUGH:
            rl_through[AK_APG, False](u, a, w, own)
        elif CELL == RC_THROUGH_JUDGED:
            rl_through[KIND, True](u, a, w, own)
        elif CELL == RC_BACK_STEP:
            rl_back_step[KIND](u, a, w)
        elif CELL == RC_BACK_DOTS:
            rl_back_dots(u, a, w)
        elif CELL == RC_BACK_FACTOR:
            rl_back_factor(a, w)
        elif CELL == RC_BACK_TURN:
            rl_back_turn(u, a, w)
        elif CELL == RC_BACK_SAMPLE:
            rl_back_sample[KIND](u, a, w, own)
        elif CELL == RC_BACK_WEIGHTS:
            rl_back_weights(u, a, w)
        elif CELL == RC_BACK_SPREAD:
            rl_back_spread(u, a, w)
        elif CELL == RC_BACK_UNSPREAD:
            rl_back_unspread(u, a, w)
        elif CELL == RC_BACK_APPRAISE:
            rl_back_appraise(u, a, w, own)
        elif CELL == RC_ASK_LAY:
            ask_lay(u, a, w)
        elif CELL == RC_ASK_BEGIN:
            ask_begin(u, a, w)
        elif CELL == RC_ASK_RENEW:
            ask_renew(u, a, w)
        elif CELL == RC_ASK_STEPPED:
            ask_stepped(u, a, w)
        elif CELL == RC_ASK_ACT:
            ask_act[KIND](u, a, w, own)
        elif CELL == RC_ASK_TAKE:
            ask_take[KIND](u, a, w, own)
        elif CELL == RC_ASK_JUDGE_ACT:
            ask_judge_act[KIND](u, a, w, own)
        elif CELL == RC_ASK_JUDGE_TAKE:
            ask_judge_take(u, a, w)
        elif CELL == RC_ASK_LEFT:
            ask_left(a, w)
        elif CELL == RC_ASK_SUM:
            ask_sum(u, a, w)
        elif CELL == RC_ASK_BACK:
            ask_back(u, a, w)
        elif CELL == RC_ASK_FORTH:
            ask_forth[KIND](u, a, w, own)
        elif CELL == RC_ASK_PAID:
            ask_paid(u, a, w)
        elif CELL == RC_ASK_SWEEP:
            ask_sweep[KIND](u, a, w, own)


comptime RlHost = WordHost[RlBody]
comptime RlDevice = WordDevice[RlBody]
