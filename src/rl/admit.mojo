# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF mojolearn.rl ASKS AND WHERE ITS ARRAYS LIE: the request's words (core/schema/functions/rl.json), read and checked once a call. Array k
has address k, its rank int k, its extents from int 15 + 8 k, its dtype word int 135 + k. Where an array lies, states and numbered actions between an
int32 array and the column, and the answers are optimize/word_given.mojo's. No state."""
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_rank_shape, f5_shape_text
from core.member_dtypes import MEMBER_F32
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from optimize.word_given import WordGiven, word_finite

# ---- the arrays (what each operation calls them: rl/rl_fn_entry.mojo)
comptime A_STATE = 0         # float64: an agent, a table
comptime A_ENV = 1           # float64: an environment; read on the host
comptime A_X0 = 2            # float32
comptime A_X1 = 3
comptime A_X2 = 4
comptime A_X3 = 5
comptime A_X4 = 6
comptime A_X5 = 7
comptime A_GRAD = 8
comptime A_GRAD2 = 9
comptime A_I0 = 10           # int32
comptime A_I1 = 11
comptime A_I2 = 12
comptime A_I3 = 13
comptime A_WIDTHS = 14       # int32, read on the host
comptime RL_FN_ADDRESSES = 15
comptime I_EXTENTS = 15
comptime I_DTYPE = 135
# ---- the whole numbers
comptime I_KIND = 150
comptime I_NS = 151
comptime I_NA = 152          # 0: none
comptime I_N = 153
comptime I_SEED = 154        # -1: none
comptime I_STEPS = 155
comptime I_LIMIT = 156       # 0: none
comptime I_HANDLES = 157     # the programs': dynamics, reward, reset, termination, observation
comptime I_MAXITER = 162
comptime I_NSTEPS = 163
comptime I_BATCH = 164
comptime I_NEPOCHS = 165
comptime I_CAP = 166
comptime I_START = 167
comptime I_FREQ = 168
comptime I_GRADS = 169
comptime I_TARGET = 170
comptime I_DELAY = 171
comptime I_DOUBLE = 172
comptime I_DUEL = 173
comptime I_NORMAL = 174
comptime I_ACT = 175
comptime I_OPT = 176
comptime I_FLAG = 177        # deterministic
comptime I_ENT_AUTO = 178
comptime I_TENT_GIVEN = 179
comptime I_FIRST = 180
comptime I_PLAN = 181        # planning_steps
comptime I_LR_SCHEDULE = 182  # a schedule object's handle; 0: a number
comptime I_CLIP_SCHEDULE = 183
comptime I_BASE = 184        # baseline
comptime I_PRIOR = 185       # prioritized_replay (DQN's)
comptime I_RMS = 185         # use_rms_prop, in the same word (A2C's)
comptime I_KL_GIVEN = 185    # target_kl is given, in the same word (PPO's)
comptime I_NOISE_GIVEN = 185  # action_noise is, in the same word (DDPG's, TD3's, SAC's)
comptime I_PITERS = 186      # prioritized_replay_beta_iters; 0: none (DQN's)
comptime I_VCLIP_SCHEDULE = 186  # clip_range_vf: -1 none, 0 a number, else a schedule object's handle, in the same word (PPO's)
comptime RL_FN_INTS = 187
# ---- the numbers
comptime N_GAMMA = 0
comptime N_LAMBDA = 1
comptime N_TOL = 2
comptime N_CLIP = 3
comptime N_TAU = 4
comptime N_LR = 5
comptime N_EPS0 = 6
comptime N_EPS1 = 7
comptime N_FRACTION = 8
comptime N_ENT = 9
comptime N_VF = 10
comptime N_MAXNORM = 11      # 0: none
comptime N_SIGMA = 12
comptime N_TSIGMA = 13
comptime N_TCLIP = 14
comptime N_TENT = 15
comptime N_PALPHA = 16
comptime N_VCLIP = 16        # clip_range_vf, in the same word (PPO's)
comptime N_PBETA = 17
comptime N_KL = 17           # target_kl, in the same word (PPO's)
comptime N_PEPS = 18         # prioritized_replay_eps (DQN's)
comptime N_RMS_EPS = 18      # rms_prop_eps, in the same word (A2C's)
comptime RL_FN_FLOATS = 19

comptime RL_MOST = 2147483647


def rl_one(count: Int) -> List[Int]:
    """The shape (count,)."""
    return List[Int](length=1, fill=count)


def rl_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def rl_same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


def rl_given(a: F5IntPtr, q: F5IntPtr, k: Int) -> WordGiven:
    """Array k where it lies: a record is float64 (float32 where a session holds it so), the others 32-bit."""
    var there = a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])
    var wide = (k == A_STATE or k == A_ENV) and not (there and (q[unsafe_offset=I_DTYPE + k] & ~DEVICE_ARRAY_BIT) == MEMBER_F32)
    return WordGiven(a[unsafe_offset=k], wide, there)


def rl_any_there(a: F5IntPtr, q: F5IntPtr) -> Bool:
    """Whether the call was lent an array on the device: its answers then stay there."""
    for k in range(RL_FN_ADDRESSES):  # small-loop(the request's arrays)
        if a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k]):
            return True
    return False


def rl_required(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")


def rl_floats(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> WordGiven:
    """Array k, float32 numbers of the shape `wanted`, all finite."""
    rl_required(a, k, name, where)
    var shape = rl_shape(q, k)
    if not rl_same(shape, wanted):
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + f5_shape_text(wanted) + ", got " + f5_shape_text(shape))
    var x = rl_given(a, q, k)
    if not word_finite(x, f5_count(wanted)):
        raise Error("ValueError: " + where + ": " + name + " must hold finite numbers")
    return x


def rl_maybe(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> WordGiven:
    """`rl_floats` of an array that may be left out."""
    if a[unsafe_offset=k] == 0:
        return WordGiven()
    return rl_floats(a, q, k, name, wanted, where)


def rl_whole(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> WordGiven:
    """Array k, int32 numbers of the shape `wanted`; their range is counted where the column runs."""
    rl_required(a, k, name, where)
    var shape = rl_shape(q, k)
    if not rl_same(shape, wanted):
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + f5_shape_text(wanted) + ", got " + f5_shape_text(shape))
    return rl_given(a, q, k)


def rl_count(q: F5IntPtr, field: Int, name: String, least: Int, most: Int, where: String) raises -> Int:
    var v = q[unsafe_offset=field]
    if v < least or v > most:
        raise Error("ValueError: " + where + ": " + name + " must be from " + String(least) + " to " + String(most) + ", got " + String(v))
    return v


def rl_number(f: F5FloatPtr, place: Int, name: String, least: Float64, most: Float64, open: Bool, where: String) raises -> Float64:
    """A number from `least` to `most` (infinity: no bound), above it where `open`."""
    var v = f[unsafe_offset=place]
    var fine = v - v == 0.0 and v >= least and v <= most and not (open and v == least)
    if not fine:
        var told = String(" above ") if open else String(" of at least ")
        raise Error("ValueError: " + where + ": " + name + " must be a finite number" + told + String(least)
                    + (" and at most " + String(most) if most - most == 0.0 else String("")) + ", got " + String(v))
    return v


def rl_seed(q: F5IntPtr, where: String) raises -> UInt64:
    """The seed, 32 bits; None is the library's fixed one (core/seed_none.mojo)."""
    var seed = q[unsafe_offset=I_SEED]
    if seed == -1:
        return seed_of_none(SEED_NONE_SAMPLER, where)
    if seed < 0 or seed > 4294967295:
        raise Error("ValueError: " + where + ": seed must be from 0 to 4294967295, got " + String(seed))
    return UInt64(seed)
