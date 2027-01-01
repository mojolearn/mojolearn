# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.bandits ASKS AND WHERE ITS ARRAYS LIE: the request's words (core/schema/functions/bandits.json), read and checked once a
call. Array k has address k, its rank int k, its extents from int 10 + 8 k, its dtype word int 90 + k. Where an array lies, the arms' whole numbers
between an array and the column, and the answers are optimize/word_given.mojo's. No state."""
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5IntPtr, f5_count, f5_rank_shape, f5_shape_text
from core.member_dtypes import MEMBER_F32
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from optimize.word_given import WordGiven, word_finite

# ---- the arrays
comptime A_STATE = 0
comptime A_ARMS = 1
comptime A_REWARDS = 2
comptime A_X = 3             # contexts
comptime A_Z = 4             # arm_features
comptime A_ADVICE = 5
comptime A_CHANCES = 6       # propensities, pscore
comptime A_TABLE = 7         # action_dist, expected_rewards
comptime A_AFTER = 7         # new_state (observe_vjp, which takes no table)
comptime A_MODEL = 8         # estimated_rewards
comptime A_GRAD = 9
comptime A_ALONG = 10         # a direction in one of the arguments (bandits/along.mojo): its rank, extents and dtype word are the last ints
comptime BD_FN_ADDRESSES = 11
comptime I_EXTENTS = 10
comptime I_DTYPE = 90
# ---- the whole numbers
comptime I_KIND = 100
comptime I_VARIANT = 101     # which of a kind's forms: added to it
comptime I_K = 102
comptime I_D = 103
comptime I_S = 104
comptime I_EXPERTS = 105
comptime I_SEED = 106        # -1: none
comptime I_ROUNDS = 107      # -1: none
comptime I_PENDING = 108
comptime I_MAXITER = 109
comptime I_BASELINE = 110
comptime I_ESTIMATOR = 111
comptime I_WRT = 112         # arm_scores_vjp: 0 contexts, 1 arm_features, 2 state; observe_vjp: words.mojo WRT_*; the probabilities': 0 state, 1 advice,
                             # 2 contexts, 3 arm_features
comptime I_POLICY = 113      # choose_arms: 0 epsilon-greedy, 1 softmax
comptime I_ETA_GIVEN = 114
comptime I_CLIP_GIVEN = 115
comptime I_ALONG_RANK = 116
comptime I_ALONG_EXTENTS = 117
comptime I_ALONG_DTYPE = 125
comptime I_ALONG_OF = 126    # the argument it is a direction in: words.mojo WRT_*
comptime BD_FN_INTS = 127
# ---- the numbers
comptime N_FIRST = 0         # epsilon, alpha, gamma, tau, prior_a, prior_mean
comptime N_SECOND = 1        # l2_lambda, eta, prior_b, prior_variance
comptime N_THIRD = 2         # decay, noise_variance
comptime N_CLIP = 3
comptime BD_FN_FLOATS = 4

comptime BD_MOST = 2147483647


def bd_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def bd_given(a: F5IntPtr, q: F5IntPtr, k: Int) -> WordGiven:
    """Array k where it lies: the record is float64 (float32 where a session holds it so), the others 32-bit."""
    var there = a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])
    var wide = k == A_STATE and not (there and (q[unsafe_offset=I_DTYPE + k] & ~DEVICE_ARRAY_BIT) == MEMBER_F32)
    return WordGiven(a[unsafe_offset=k], wide, there)


def bd_after(a: F5IntPtr, q: F5IntPtr) -> WordGiven:
    """The record observe answered, where its gradient is asked: float64, or float32 where a session holds it so, as A_STATE."""
    var x = bd_given(a, q, A_AFTER)
    x.wide = not (x.there and (q[unsafe_offset=I_DTYPE + A_AFTER] & ~DEVICE_ARRAY_BIT) == MEMBER_F32)
    return x


def bd_any_there(a: F5IntPtr, q: F5IntPtr) -> Bool:
    """Whether the call was lent an array on the device: its answers then stay there."""
    for k in range(A_ALONG):  # small-loop(the request's arrays)
        if a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k]):
            return True
    return a[unsafe_offset=A_ALONG] != 0 and on_device(q[unsafe_offset=I_ALONG_DTYPE])


def bd_along_given(a: F5IntPtr, q: F5IntPtr, wanted: List[Int], name: String, where: String) raises -> WordGiven:
    """The direction along, float32 numbers of the shape of the argument `name`, all finite."""
    var shape = f5_rank_shape(q, I_ALONG_RANK, I_ALONG_EXTENTS)
    if f5_shape_text(shape) != f5_shape_text(wanted):
        raise Error("ValueError: " + where + ": along must have the shape of " + name + ", " + f5_shape_text(wanted) + ", got " + f5_shape_text(shape))
    var x = WordGiven(a[unsafe_offset=A_ALONG], False, on_device(q[unsafe_offset=I_ALONG_DTYPE]))
    if not word_finite(x, f5_count(wanted)):
        raise Error("ValueError: " + where + ": along must hold finite numbers")
    return x


def bd_required(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")


def bd_floats(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> WordGiven:
    """Array k, float32 numbers of the shape `wanted`, all finite: one scan where it lies."""
    bd_required(a, k, name, where)
    if f5_shape_text(bd_shape(q, k)) != f5_shape_text(wanted):
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + f5_shape_text(wanted) + ", got " + f5_shape_text(bd_shape(q, k)))
    var x = bd_given(a, q, k)
    if not word_finite(x, f5_count(wanted)):
        raise Error("ValueError: " + where + ": " + name + " must hold finite numbers")
    return x


def bd_count(q: F5IntPtr, field: Int, name: String, least: Int, most: Int, where: String) raises -> Int:
    var v = q[unsafe_offset=field]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def bd_seed(q: F5IntPtr, where: String) raises -> UInt64:
    """The seed, 32 bits; None is the library's fixed one (core/seed_none.mojo)."""
    var seed = q[unsafe_offset=I_SEED]
    if seed == -1:
        return seed_of_none(SEED_NONE_SAMPLER, where)
    if seed < 0 or seed > 4294967295:
        raise Error("ValueError: " + where + ": seed must be from 0 to 4294967295, got " + String(seed))
    return UInt64(seed)
