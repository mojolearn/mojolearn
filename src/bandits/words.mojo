# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF mojolearn.bandits: the record a policy is, the frame its launches read, the launches' numbers. Host; no state.

THE RECORD is one float64 array: BH_LEN numbers of settings, then, for K arms, d features of a round, s features an arm has of its own and M weights
(M = K, or the experts of EXP4),
    n (K), the rounds each arm was taken; S (K), the sum of its rewards; Q (K), the sum of their squares; W (M), the logarithms of the weights
    G (K, D, D), D = d + s: each arm's sum of products of (x, z), with the ridge on the diagonal of the x part; of a logistic policy its precision
    h (K, D): each arm's sum of rewards times (x, z); of a logistic policy 0
    V (K, d, d) = L^-1 of G_xx = L L';  C (K, d, s) = V G_xz;  theta (K, d);  V0 (s, s) and beta (s), of the shared part
The last five are made of the ones before them, so that a choice costs one launch. What a policy does not use has no places.

THE FRAME is the column's first F_LEN words: whole numbers as they are (not as float64), and the four parameters as float64 words."""
from optimize.word_column import WordP

comptime BW = WordP

# ---- the record's settings
comptime BANDIT_MAGIC = 13640101
comptime BH_MAGIC = 0
comptime BH_KIND = 1
comptime BH_K = 2
comptime BH_D = 3
comptime BH_S = 4
comptime BH_M = 5
comptime BH_ROUNDS = 6       # the rounds told
comptime BH_SEED_LOW = 7     # 16 bits each
comptime BH_SEED_HIGH = 8
comptime BH_P0 = 9
comptime BH_P1 = 10
comptime BH_P2 = 11
comptime BH_P3 = 12
comptime BH_LEN = 24

# ---- the policies, and what P0 .. P3 are
comptime BK_EPSILON = 0      # epsilon, -, decay
comptime BK_UCB1 = 1         # alpha
comptime BK_TUNED = 2
comptime BK_KL = 3
comptime BK_BETA = 4         # prior_a, prior_b
comptime BK_NORMAL = 5       # prior_mean, prior_variance, noise_variance
comptime BK_SOFTMAX = 6      # tau
comptime BK_EXP3 = 7         # gamma, eta
comptime BK_EXP3_IX = 8
comptime BK_EXP4 = 9
comptime BK_EXP4_IX = 10
comptime BK_GRADIENT = 11    # alpha, baseline (1 or 0)
comptime BK_LIN_UCB = 12     # alpha, l2_lambda
comptime BK_LIN_TS = 13
comptime BK_LIN_GREEDY = 14  # epsilon, l2_lambda, decay
comptime BK_LOGIT_UCB = 15   # alpha, l2_lambda, -, max_iter
comptime BK_LOGIT_TS = 16
comptime BK_COUNT = 17

# ---- the frame
comptime F_K = 0
comptime F_D = 1
comptime F_S = 2
comptime F_M = 3
comptime F_ROUND = 4         # the number of the first round asked
comptime F_WAIT = 5          # of them, the rounds asked before and not told
comptime F_TOLD = 6
comptime F_SEED = 7
comptime F_P0 = 8            # float64 words
comptime F_P1 = 9
comptime F_P2 = 10
comptime F_P3 = 11
comptime F_N = 12            # the rounds of the call
comptime F_X = 13            # places: the contexts, the arms' features, the advice, the arms taken, the rewards, the propensities
comptime F_Z = 14
comptime F_ADV = 15          # (0: none)
comptime F_ARM = 16
comptime F_REW = 17
comptime F_PROP = 18         # (0: none)
comptime F_AN = 19           # the record's parts
comptime F_AS = 20
comptime F_AQ = 21
comptime F_AW = 22
comptime F_AG = 23
comptime F_AH = 24
comptime F_AV = 25
comptime F_AC = 26
comptime F_AT = 27
comptime F_A0 = 28
comptime F_AB = 29
comptime F_ORDER = 30        # the rounds of each arm, arm after arm
comptime F_START = 31        # where an arm's stand, a run of rounds each
comptime F_COUNT = 32        # how many, an arm
comptime F_HELD = 33         # the record the sums were moved from (bandits/along.mojo; 0: none): a Beta draw is that one's, moved with them
comptime F_LEN = 40

#: the terms one thread adds up where a sum is over the rounds: the runs' sums are then added in order
comptime BD_RUN = 256

# ---- the launches
comptime BC_SCORE = 1
comptime BC_LINEAR = 2
comptime BC_WEIGH = 3
comptime BC_MIX = 4
comptime BC_LARGEST = 5
comptime BC_EXPLORE = 6
comptime BC_DRAW = 7
comptime BC_SPIKE = 8
comptime BC_WRONG = 9
comptime BC_FOLD = 10
comptime BC_TALLY = 11
comptime BC_GAIN = 12
comptime BC_USUAL = 13
comptime BC_START = 14
comptime BC_PLACE = 15
comptime BC_GRAM = 16
comptime BC_FACTOR = 17
comptime BC_INVERSE = 18
comptime BC_CROSS = 19
comptime BC_SCHUR = 20
comptime BC_LOWER = 21
comptime BC_UPPER = 22
comptime BC_LESS = 23
comptime BC_LOGIT = 24
comptime BC_RADIUS = 25
comptime BC_PULL = 26
comptime BC_STEP = 27
comptime BC_COPY = 28
comptime BC_LINEAR_BACK = 29
comptime BC_TERM = 30
comptime BC_PAIRS = 31
comptime BC_VALUE = 32
comptime BC_RESIDUAL = 33
comptime BC_ERROR = 34
comptime BC_TERM_BACK = 35
comptime BC_GAP = 36
comptime BC_RUNSUM = 37
comptime BC_BEFORE = 38
comptime BC_RUNNING = 39
comptime BC_GAP_BACK = 40
comptime BC_GAP_PART = 41
comptime BC_SOFT_BACK = 42
comptime BC_PROB_PART = 43
comptime BC_PROB_BACK = 44
comptime BC_MEANS = 45
comptime BC_TOP = 46
comptime BC_UNSURE = 47
comptime BC_RIGHT = 48
comptime BC_REWARD_BACK = 49
comptime BC_ADVISE = 50
comptime BC_LEAN = 51
comptime BC_ARM_BACK = 52
comptime BC_WIDTH_BACK = 53
comptime BC_RECORD_BACK = 54
comptime BC_SHARED_BACK = 55
comptime BC_ADVICE_BACK = 56
comptime BC_ODDS_BACK = 57
comptime BC_TOLD_BACK = 58
comptime BC_LEAN_BACK = 59
comptime BC_HALF = 60
comptime BC_TIMES = 61
comptime BC_BENT = 62
comptime BC_CROSS_BACK = 63
comptime BC_INVERSE_BACK = 64
comptime BC_GRAM_BACK = 65
comptime BC_ROUND_BACK = 66
comptime BC_CURVE_BACK = 67
comptime BC_SLOPES = 68
comptime BC_LOGIT_BACK = 69
comptime BC_STATE_BACK = 70
comptime BC_BETA_BACK = 71
comptime BC_LAW = 72         # (bandits/thompson_cells.mojo, this and the next four)
comptime BC_CHANCE = 73
comptime BC_CHANCE_BACK = 74
comptime BC_LAW_SHARED = 75
comptime BC_CHANCE_HELD = 76
comptime BC_CHANCE_HELD_BACK = 77
comptime BC_ALONG_MOST = 78  # (bandits/along.mojo, this and the next four)
comptime BC_ALONG_STEP = 79
comptime BC_ALONG_MOVE = 80
comptime BC_ALONG_SLOPE = 81
comptime BC_ALONG_TAKEN = 82

# ---- the forms of BC_GAIN and BC_ADVISE (a launch's KIND): what a round adds
comptime GF_SHARE = 0        # eta r / p
comptime GF_IMPLICIT = 1     # -eta (1 - r) / (p + gamma)
comptime GF_GIVEN = 2        # a number of the round's

# ---- what a gradient of observe is in (the request's I_WRT)
comptime WRT_REWARDS = 0
comptime WRT_STATE = 1
comptime WRT_CONTEXTS = 2
comptime WRT_ARM_FEATURES = 3
comptime WRT_ADVICE = 4
comptime WRT_PROPENSITIES = 5

# ---- the forms of BC_REWARD_BACK (a launch's KIND)
comptime RB_SUMS = 0         # the sums of the rewards and of their squares alone
comptime RB_SHARE = 1        # and EXP3's weights
comptime RB_IMPLICIT = 2     # EXP3-IX's
comptime RB_STEP = 3         # the gradient policy's
comptime RB_LINEAR = 4       # and a regression's sums and coefficients
comptime RB_LOGISTIC = 5     # and a logistic regression's coefficients

# ---- estimate_policy_value's estimators (a launch's KIND)
comptime OPE_IPS = 0
comptime OPE_SNIPS = 1
comptime OPE_DM = 2
comptime OPE_DR = 3


@always_inline
def fw(w: BW, field: Int) -> Int:
    """A whole number of the frame."""
    return Int(w[unsafe_offset=field])


def bd_runs(n: Int) -> Int:
    return (n + BD_RUN - 1) // BD_RUN


def bd_is_linear(kind: Int) -> Bool:
    return kind >= BK_LIN_UCB


def bd_is_logistic(kind: Int) -> Bool:
    return kind >= BK_LOGIT_UCB


def bd_has_experts(kind: Int) -> Bool:
    return kind == BK_EXP4 or kind == BK_EXP4_IX


def bd_is_sampled(kind: Int) -> Bool:
    """A Thompson sampler: the arm of the largest draw, whose probability is an integral (bandits/thompson_cells.mojo)."""
    return kind == BK_BETA or kind == BK_NORMAL or kind == BK_LIN_TS or kind == BK_LOGIT_TS


def bd_is_weighed(kind: Int) -> Bool:
    """A policy that draws an arm from probabilities made of its weights."""
    return kind >= BK_SOFTMAX and kind <= BK_GRADIENT


def bd_explores(kind: Int) -> Bool:
    return kind == BK_EPSILON or kind == BK_LIN_GREEDY


struct BdPlaces(ImplicitlyCopyable, Movable):
    """Where the record's parts stand, from its first number."""

    var k: Int
    var d: Int
    var s: Int
    var m: Int

    def __init__(out self, k: Int, d: Int, s: Int, m: Int):
        self.k = k
        self.d = d
        self.s = s
        self.m = m

    def wide(self) -> Int:
        return self.d + self.s

    def counts(self) -> Int:
        return BH_LEN

    def sums(self) -> Int:
        return BH_LEN + self.k

    def squares(self) -> Int:
        return BH_LEN + 2 * self.k

    def weights(self) -> Int:
        return BH_LEN + 3 * self.k

    def gram(self) -> Int:
        return self.weights() + self.m

    def slopes(self) -> Int:
        return self.gram() + self.k * self.wide() * self.wide()

    def inverse(self) -> Int:
        return self.slopes() + self.k * self.wide()

    def cross(self) -> Int:
        return self.inverse() + self.k * self.d * self.d

    def theta(self) -> Int:
        return self.cross() + self.k * self.d * self.s

    def shared_inverse(self) -> Int:
        return self.theta() + self.k * self.d

    def beta(self) -> Int:
        return self.shared_inverse() + self.s * self.s

    def total(self) -> Int:
        return self.beta() + self.s

    def frame(self, at: Int) -> List[UInt64]:
        """A frame with the sizes and the places of a record that stands at `at`."""
        var words = List[UInt64](length=F_LEN, fill=UInt64(0))
        words[F_K] = UInt64(self.k)
        words[F_D] = UInt64(self.d)
        words[F_S] = UInt64(self.s)
        words[F_M] = UInt64(self.m)
        words[F_AN] = UInt64(at + self.counts())
        words[F_AS] = UInt64(at + self.sums())
        words[F_AQ] = UInt64(at + self.squares())
        words[F_AW] = UInt64(at + self.weights())
        words[F_AG] = UInt64(at + self.gram())
        words[F_AH] = UInt64(at + self.slopes())
        words[F_AV] = UInt64(at + self.inverse())
        words[F_AC] = UInt64(at + self.cross())
        words[F_AT] = UInt64(at + self.theta())
        words[F_A0] = UInt64(at + self.shared_inverse())
        words[F_AB] = UInt64(at + self.beta())
        return words^
