# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF mojolearn.rl: what an environment, a table and an agent are as arrays, the frame their launches read, and the launches' numbers. Host; no
state.

AN ENVIRONMENT is one float64 array: EH_LEN numbers of settings, the lowest and the highest action (na each), then the plans of its programs
(usermodel/words.mojo), a number a word: an integer as a number, an immediate or a constant as itself (rl/env.mojo).

A TABLE (QLearning, SARSA, ExpectedSARSA) is one float64 array: TH_LEN settings, Q (S, A), then TE_WORDS numbers for each environment.

AN AGENT is one float64 array: RH_LEN settings, its environment, then the parts `rl/agent.mojo AgentPlaces` lays out, the transitions last.

THE FRAME is the column's first F_LEN words: whole numbers as they are (not as float64), and the parameters as float64 words.

THE DRAWS are functions of the seed, a stream (RS_*) and a place in it: an environment's step number, an episode's or an update's. So a run of n steps and
then m is a run of n + m, and every device draws alike."""
from optimize.word_column import WordP

comptime RW = WordP

# ---------------------------------------------------------------- an environment's settings
comptime ENV_MAGIC = 13650101
comptime EH_MAGIC = 0
comptime EH_NS = 1           # the numbers of a state
comptime EH_NO = 2           # of an observation
comptime EH_NA = 3           # of an action: 1 where the actions are numbered
comptime EH_ND = 4           # how many numbered actions; 0: the action is numbers
comptime EH_NU = 5           # the uniforms a step takes
comptime EH_NR = 6           # and a reset
comptime EH_LIMIT = 7        # max_episode_steps; 0: none
comptime EH_BOUNDED = 8      # the action's bounds are finite
comptime EH_STEP_AT = 9      # the plans: where each begins in the record, its words, its operations
comptime EH_STEP_LEN = 10
comptime EH_STEP_WORK = 11
comptime EH_RESET_AT = 12
comptime EH_RESET_LEN = 13
comptime EH_RESET_WORK = 14
comptime EH_SEE_AT = 15      # the observation's; 0: the state itself
comptime EH_SEE_LEN = 16
comptime EH_SEE_WORK = 17
comptime EH_SLOTS = 18       # the most words an evaluation of one of them holds
comptime EH_LEN = 24

# ---------------------------------------------------------------- a table's settings
comptime TABLE_MAGIC = 13650201
comptime TH_MAGIC = 0
comptime TH_KIND = 1
comptime TH_S = 2
comptime TH_A = 3
comptime TH_N = 4            # the environments
comptime TH_STEPS = 5        # the steps each has taken
comptime TH_SEED_LOW = 6     # 16 bits each
comptime TH_SEED_HIGH = 7
comptime TH_ALPHA = 8
comptime TH_GAMMA = 9
comptime TH_EPS0 = 10
comptime TH_EPS1 = 11
comptime TH_FRACTION = 12
comptime TH_LEN = 16
comptime TK_Q = 0
comptime TK_SARSA = 1
comptime TK_EXPECTED = 2
# an environment's own numbers
comptime TE_STATE = 0        # -1: none yet
comptime TE_ACTION = 1       # SARSA's, chosen with the step before; -1: none
comptime TE_EPISODE = 2      # the episodes begun
comptime TE_RETURN = 3       # the rewards of the one that runs
comptime TE_TOTAL = 4        # of those that ended
comptime TE_WORDS = 5

# ---------------------------------------------------------------- an agent's settings
comptime AGENT_MAGIC = 13650301
comptime RH_MAGIC = 0
comptime RH_KIND = 1
comptime RH_N = 2            # the environments
comptime RH_SEED_LOW = 3
comptime RH_SEED_HIGH = 4
comptime RH_ENV = 5          # the environment's numbers
comptime RH_STEPS = 6        # the steps each environment has taken
comptime RH_TOLD = 7         # the transitions stored, those the ring has let go among them
comptime RH_ROWS = 8         # the rows the record holds
comptime RH_CAP = 9          # buffer_size
comptime RH_UPDATES = 10     # the optimizer's steps of net 0 (of the critic, where there is one)
comptime RH_ACTOR = 11       # of the actor
comptime RH_EPOCHS = 12      # the passes over a rollout
comptime RH_ACT = 13         # the activation (AC_*)
comptime RH_OPT = 14         # the optimizer (OP_*)
comptime RH_NSTEPS = 15
comptime RH_BATCH = 16
comptime RH_NEPOCHS = 17
comptime RH_START = 18       # learning_starts
comptime RH_FREQ = 19        # train_freq
comptime RH_GRADS = 20       # gradient_steps
comptime RH_TARGET = 21      # target_update_interval
comptime RH_DELAY = 22       # policy_delay
comptime RH_DOUBLE = 23
comptime RH_DUEL = 24
comptime RH_NORMAL = 25      # normalize_advantage
comptime RH_AUTO = 26        # the entropy coefficient is learned
comptime RH_LR = 27
comptime RH_GAMMA = 28
comptime RH_LAMBDA = 29
comptime RH_CLIP = 30
comptime RH_ENT = 31
comptime RH_VF = 32
comptime RH_MAXNORM = 33     # 0: no clipping
comptime RH_EPS0 = 34
comptime RH_EPS1 = 35
comptime RH_FRACTION = 36
comptime RH_TAU = 37
comptime RH_SIGMA = 38       # action_noise
comptime RH_TSIGMA = 39      # target_policy_noise
comptime RH_TCLIP = 40
comptime RH_TENT = 41        # target_entropy
comptime RH_LAYERS = 42      # the hidden layers, then their widths
comptime RH_WIDTHS = 43
comptime RL_MOST_LAYERS = 8
comptime RH_LOSS = 51        # the mean loss of the last update's batch
comptime RH_ENDED = 52       # the episodes that ended in the last call of learn, and the sum of their returns
comptime RH_RETURNS = 53
comptime RH_LEN = 64

comptime AK_DQN = 0
comptime AK_A2C = 1
comptime AK_PPO = 2
comptime AK_DDPG = 3
comptime AK_TD3 = 4
comptime AK_SAC = 5
comptime AK_APG = 6
comptime AK_COUNT = 7

comptime AC_TANH = 0
comptime AC_RELU = 1

comptime OP_ADAM = 0
comptime OP_RMSPROP = 1
comptime OP_SGD = 2

# an environment's own numbers in an agent, behind its state's
comptime ES_ELAPSED = 0
comptime ES_RETURN = 1
comptime ES_EPISODE = 2
comptime ES_ENDED = 3        # the episodes that ended since the call began, and the sum of their returns
comptime ES_RETURNS = 4
comptime ES_WORDS = 5

# ---------------------------------------------------------------- the frame
comptime F_NS = 0
comptime F_NO = 1
comptime F_NA = 2
comptime F_ND = 3
comptime F_NU = 4
comptime F_NR = 5
comptime F_LIMIT = 6
comptime F_STEP = 7          # places among the plans
comptime F_RESET = 8
comptime F_SEE = 9           # (0: none)
comptime F_LOW = 10          # places of the action's bounds
comptime F_HIGH = 11
comptime F_BOUNDED = 12
comptime F_SEED = 13
comptime F_N = 14
comptime F_ES = 15           # the environments' states, ns + ES_WORDS numbers each
comptime F_ROWS = 16         # the transitions, F_ROW numbers each
comptime F_ROW = 17
comptime F_CAP = 18          # the ring's rows
comptime F_PI = 19           # networks: net 0 (the policy, or the action values), net 1 (the critics), and their targets
comptime F_Q = 20
comptime F_TPI = 21
comptime F_TQ = 22
comptime F_TWIN = 23         # how many critics
comptime F_DUEL = 24
comptime F_DOUBLE = 25
comptime F_BATCH = 26
comptime F_SCR = 27          # the samples' evaluations, 2 S words each
comptime F_LOSS = 28         # a number a sample
comptime F_LOGP = 29         # SAC's log-probability of the action drawn, a sample
comptime F_ADV = 30          # the advantages' mean and 1 / deviation
comptime F_NORMAL = 31
comptime F_LALPHA = 32       # the logarithm of the entropy coefficient
comptime F_OWN_ENV = 33      # a unit's own words: its networks' first, the programs', the uniforms, two actions, an observation
comptime F_OWN_U = 34
comptime F_OWN_A = 35
comptime F_OWN_O = 36
comptime F_EPSN = 37         # the steps epsilon falls over
comptime F_S = 38            # dynamic programming and tables
comptime F_A = 39
comptime F_P = 40
comptime F_R = 41
comptime F_EACH = 42         # 1: the rewards are given for each next state
comptime F_QT = 43           # the table Q
comptime F_TE = 44           # the environments' own numbers
comptime F_END = 45          # the terminal states' flags (0: none)
comptime F_FIRST = 46        # the states an episode begins in, and how many
comptime F_FIRSTS = 47
comptime F_TK = 48           # the table's kind
comptime F_T = 49            # a trajectory's steps
comptime F_GAMMA = 64        # float64 words
comptime F_LAMBDA = 65
comptime F_CLIP = 66
comptime F_ENT = 67
comptime F_VF = 68
comptime F_EPS0 = 69
comptime F_EPS1 = 70
comptime F_SIGMA = 71
comptime F_TSIGMA = 72
comptime F_TCLIP = 73
comptime F_TENT = 74
comptime F_TAU = 75
comptime F_LR = 76
comptime F_MAXNORM = 77
comptime F_LEN = 80

#: the terms one thread adds up where a sum is over samples or weights: the runs' sums are then added in order
comptime RL_RUN = 256

# ---------------------------------------------------------------- the streams of a seed
comptime RS_INIT: UInt64 = 1      # the first weights
comptime RS_RESET: UInt64 = 2     # episodes' first states
comptime RS_ENV: UInt64 = 3       # the environments' steps
comptime RS_ACT: UInt64 = 4       # the actions' uniforms
comptime RS_GAUSS: UInt64 = 5     # and normals
comptime RS_PICK: UInt64 = 6      # the transitions of a batch
comptime RS_TARGET: UInt64 = 7    # the target policy's normals
comptime RS_CURRENT: UInt64 = 8   # the learned policy's
comptime RS_EVAL: UInt64 = 9      # evaluate_policy's episodes, and two more streams behind it
comptime RS_SHUFFLE: UInt64 = 1024  # pass e over a rollout: stream 1024 + e

# ---------------------------------------------------------------- the launches
comptime RC_COPY = 1
comptime RC_RUNS = 2
comptime RC_FOLD = 3
comptime RC_MOST = 4
comptime RC_SWEEP = 5
comptime RC_Q = 6
comptime RC_IMPROVE = 7
comptime RC_COSTATE = 8
comptime RC_SHARE_R = 9
comptime RC_SHARE_P = 10
comptime RC_SHARE_PI = 11
comptime RC_UNSURE = 12
comptime RC_GAE = 13
comptime RC_GAE_BACK = 14
comptime RC_TARGET = 15
comptime RC_TARGET_BACK = 16
comptime RC_CLIPPED = 17
comptime RC_CLIPPED_BACK = 18
comptime RC_POLYAK = 19
comptime RC_ENV_RESET = 20
comptime RC_ENV_STEP = 21
comptime RC_ENV_BACK = 22
comptime RC_TABLE_BEGIN = 23
comptime RC_TABLE_ACT = 24
comptime RC_TABLE_WALK = 25
comptime RC_TABLE_TELL = 26
comptime RC_TABLE_TAKE = 27
comptime RC_TABLE_BEST = 28
comptime RC_TABLE_BACK = 29
comptime RC_STRANGE = 30
comptime RC_START = 31
comptime RC_WALK = 32
comptime RC_ROLL_GAE = 33
comptime RC_MOMENTS = 34
comptime RC_SPREAD = 35
comptime RC_SAMPLE = 36
comptime RC_ACTOR = 37
comptime RC_WEIGHTS = 38
comptime RC_SQUARES = 39
comptime RC_RATE = 40
comptime RC_STEP = 41
comptime RC_ALPHA = 42
comptime RC_TELL = 43
comptime RC_APPRAISE = 44
comptime RC_PREDICT = 45
comptime RC_PREDICT_BACK = 46
comptime RC_EPISODE = 47
comptime RC_ENDED = 48
comptime RC_THROUGH = 49
comptime RC_MEAN = 50
comptime RC_DEVIATION = 51

# ---- the forms of RC_SWEEP (a launch's KIND): by which actions a state is valued
comptime SW_BEST = 0
comptime SW_POLICY = 1
comptime SW_TAKEN = 2

# ---- the forms of RC_RATE and RC_STEP are OP_*; of RC_WALK, RC_SAMPLE, RC_ACTOR, RC_PREDICT and RC_EPISODE AK_*; of RC_GAE 1 for discounted_returns


@always_inline
def fw(w: RW, field: Int) -> Int:
    """A whole number of the frame."""
    return Int(w[unsafe_offset=field])


def rl_runs(n: Int) -> Int:
    return (n + RL_RUN - 1) // RL_RUN


def agent_off_policy(kind: Int) -> Bool:
    """An agent that learns from a ring of transitions."""
    return kind == AK_DQN or kind == AK_DDPG or kind == AK_TD3 or kind == AK_SAC


def agent_has_critic(kind: Int) -> Bool:
    """An actor and its critics, two networks."""
    return kind == AK_DDPG or kind == AK_TD3 or kind == AK_SAC
