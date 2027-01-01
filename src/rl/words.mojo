# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF mojolearn.rl: what an environment, a table and an agent are as arrays, the frame their launches read, and the launches' numbers. Host; no
state.

AN ENVIRONMENT is one float64 array: EH_LEN numbers of settings, the lowest and the highest action (na each), then the plans of its programs
(usermodel/words.mojo), a number a word: an integer as a number, an immediate or a constant as itself (rl/env.mojo); of one whose programs call functions
of the library (EH_ASKED) the programs' files and sizes instead.

A TABLE (QLearning, SARSA, ExpectedSARSA) is one float64 array: TH_LEN settings, Q (S, A), then for each environment TE_RING numbers, the last n_steps
pairs and the last n_steps rewards of its episode, and then, of an agent that plans, its model (TM_*).

AN AGENT is one float64 array: RH_LEN settings, its environment, then the parts `rl/agent.mojo AgentPlaces` lays out, the transitions last.

THE FRAME is the column's first F_LEN words: whole numbers as they are (not as float64), and the parameters as float64 words.

THE DRAWS are functions of the seed, a kind (RS_*), WHOSE they are and a place: every environment, every update, every pass over a rollout and every
episode of an evaluation has a stream of its own, number RS_KINDS whose + kind, and counts its draws from 0. So no draw depends on how many environments
step together, on the batch's size or on the launches: the first environments of two agents of one seed draw alike whatever n_envs is, a run of n steps
and then m is a run of n + m, and every device draws alike."""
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
comptime EH_STEP_AT = 9      # the plans: where each begins in the record, its words, its operations (EH_ASKED: the programs' files)
comptime EH_STEP_LEN = 10
comptime EH_STEP_WORK = 11
comptime EH_RESET_AT = 12
comptime EH_RESET_LEN = 13
comptime EH_RESET_WORK = 14
comptime EH_SEE_AT = 15      # the observation's; 0: the state itself
comptime EH_SEE_LEN = 16
comptime EH_SEE_WORK = 17
comptime EH_SLOTS = 18       # the most words an evaluation of one of them holds
comptime EH_ASKED = 19       # 1: a program calls functions of the library, and all of them are replayed (rl/asked.mojo)
comptime EH_LEN = 24

# ---------------------------------------------------------------- a table's settings
comptime TABLE_MAGIC = 13650202
comptime TH_MAGIC = 0
comptime TH_KIND = 1
comptime TH_S = 2
comptime TH_A = 3
comptime TH_N = 4            # the environments
comptime TH_STEPS = 5        # the steps each has taken
comptime TH_SEED_LOW = 6     # 16 bits each
comptime TH_SEED_HIGH = 7
comptime TH_M = 8            # n_steps: the rewards of a target
comptime TH_PLAN = 9         # planning_steps: the updates from the model after each step
comptime TH_PLANNED = 10     # the rounds of planning made
comptime TH_ALPHA = 11
comptime TH_GAMMA = 12
comptime TH_EPS0 = 13
comptime TH_EPS1 = 14
comptime TH_FRACTION = 15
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
comptime TE_HELD = 5         # the steps of the one that runs
comptime TE_RING = 6         # its last n_steps pairs, step h's at h modulo n_steps, and then their rewards
# the model of an agent that plans: three numbers a pair, one part behind another, and how many pairs were taken
comptime TM_REWARD = 0
comptime TM_NEXT = 1         # the next state + 1, negative where it ended the episode; 0: the pair was never taken
comptime TM_LIST = 2         # the pairs taken, in the order they first were
comptime TM_PARTS = 3

# ---------------------------------------------------------------- an agent's settings
comptime AGENT_MAGIC = 13650303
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
comptime RH_NSTEPS = 15      # a rollout's steps, or the rewards of DQN's target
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
comptime RH_TOP = 54         # the largest priority given so far, to the power alpha: a new transition's
comptime RH_PRIOR = 55       # 1: the replay is prioritized
comptime RH_PALPHA = 56
comptime RH_PBETA = 57       # the importance weights' first exponent
comptime RH_PITERS = 58      # the steps it rises to 1 over; 0: a call's
comptime RH_PEPS = 59
comptime RH_BASE = 60        # 1: the advantages count from the value; 0: REINFORCE
comptime RH_RMS_EPS = 61     # RMSprop's small number
comptime RH_VCLIP = 62       # clip_range_vf; 0: none
comptime RH_KL = 63          # target_kl; 0: none
comptime RH_LRS = 64         # the learning rate's schedule (rl/schedule.mojo), RL_SCHEDULE numbers; the first 0: none
comptime RH_CLIPS = 72       # the clip range's
comptime RH_VCLIPS = 80      # clip_range_vf's
comptime RL_SCHEDULE = 8
comptime RH_LEN = 88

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
comptime OP_RMSPROP = 1      # PyTorch's: the running square begins at 0, and the small number is added to its root
comptime OP_SGD = 2
comptime OP_RMSPROP_TF = 3   # TensorFlow's: the running square begins at 1, and the small number is added under the root
comptime OP_UNSAID = 4       # a request's: the optimizer is not given, and use_rms_prop says (A2C)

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
comptime F_STEP = 7          # places of the programs' plans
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
comptime F_SCR = 27          # the samples' evaluations, F_SCW words each
comptime F_LOSS = 28         # a number a sample
comptime F_LOGP = 29         # a number a sample: SAC's log-probability of the action drawn, or, for PPO's target_kl, (r - 1) - log r (0: none is asked)
comptime F_ADV = 30          # the advantages' mean and 1 / deviation
comptime F_NORMAL = 31
comptime F_LALPHA = 32       # the logarithm of the entropy coefficient
comptime F_SCW = 33
comptime F_OWN_U = 34        # a unit's own words: an evaluation's first, the uniforms, two actions and a network's seeds, an observation or a step's gradients
comptime F_OWN_A = 35
comptime F_OWN_O = 36
comptime F_EPSN = 37         # the steps epsilon falls over
comptime F_S = 38            # dynamic programming and tables
comptime F_A = 39
comptime F_P = 40
comptime F_R = 41
comptime F_EACH = 42         # 1: the rewards are given for each next state
comptime F_QT = 43           # the table Q
comptime F_TE = 44           # the environments' own numbers, F_TEW each
comptime F_END = 45          # the terminal states' flags (0: none)
comptime F_FIRST = 46        # the states an episode begins in, and how many
comptime F_FIRSTS = 47
comptime F_TK = 48           # the table's kind
comptime F_T = 49            # a trajectory's steps
comptime F_M = 50            # n_steps, a table's or DQN's
comptime F_TEW = 51
comptime F_MODEL = 52        # the table's model (0: none)
comptime F_PLAN = 53
comptime F_SCQ = 54          # a second evaluation a sample (the critics' in the actor's launch), F_SCW words each
comptime F_ENVS = 55         # an evaluation of a program for each environment (RC_THROUGH), F_ENVW words each
comptime F_ENVW = 56
comptime F_BASE = 57
comptime F_PRIOR = 58        # 1: a row's last number is its priority
comptime F_TREE = 59         # the priorities' runs: where levels 1 to 4 begin (two words a run: its sum and its least)
comptime F_PICK = 63         # the rows a batch took, and how far each was off
comptime F_OFF = 64
comptime F_TOP = 65          # the place of RH_TOP
comptime F_AT = 66           # a replayed environment's room (rl/asked.mojo), whether it is laid a unit beside another, and what is seen now
comptime F_BESIDE = 67
comptime F_SEEN = 68
comptime F_GAMMA = 72        # float64 words
comptime F_LAMBDA = 73
comptime F_ENT = 74
comptime F_VF = 75
comptime F_EPS0 = 76
comptime F_EPS1 = 77
comptime F_SIGMA = 78
comptime F_TSIGMA = 79
comptime F_TCLIP = 80
comptime F_TENT = 81
comptime F_TAU = 82
comptime F_CLIP = 83
comptime F_MAXNORM = 84
comptime F_PALPHA = 85
comptime F_PEPS = 86
comptime F_GAMMAM = 87       # gamma to the power n_steps
comptime F_LEN = 88

#: the terms one thread adds up where a sum is over samples or weights: the runs' sums are then added in order
comptime RL_RUN = 256

# ---------------------------------------------------------------- the draws: a kind's stream of number `whose` is RS_KINDS whose + kind
comptime RS_KINDS = 16
comptime RS_ASKED_GAUSS = 0  # predict's normals, whose 0
comptime RS_INIT = 1         # the first weights, whose 0
comptime RS_RESET = 2        # an environment's first states, episode after episode
comptime RS_ENV = 3          # its steps
comptime RS_ACT = 4          # its actions' uniforms
comptime RS_GAUSS = 5        # and normals
comptime RS_PICK = 6         # an update's transitions
comptime RS_TARGET = 7       # the target policy's normals in it
comptime RS_CURRENT = 8      # the learned policy's
comptime RS_EVAL = 9         # an episode of evaluate_policy: its first state, its steps, its actions' uniforms and normals
comptime RS_EVAL_ENV = 10
comptime RS_EVAL_ACT = 11
comptime RS_EVAL_GAUSS = 12
comptime RS_SHUFFLE = 13     # a pass over a rollout
comptime RS_PLAN = 14        # an environment's planning
comptime RS_ASKED_ACT = 15   # predict's uniforms, whose 0
#: SAC's action_noise draws from the stream its action's normals do, this many places on, which no walk reaches
comptime RL_NOISE_PLACE = 1 << 52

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
comptime RC_TABLE_PLAN = 23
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
comptime RC_HELD = 40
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
comptime RC_DESCEND = 52
comptime RC_FOLLOW = 53
comptime RC_TREE = 54
comptime RC_PRIOR = 55
comptime RC_TOP = 56
comptime RC_TABLE_MODEL = 57
comptime RC_TABLE_VALUES_BACK = 58
comptime RC_PRICES = 59
comptime RC_THROUGH_JUDGED = 60
comptime RC_ADDED = 61
comptime RC_TELL_BACK = 62
comptime RC_ROWS_KEPT = 63
# back through the updates a rollout paid for (rl/update_back_cells.mojo)
comptime RC_BACK_STEP = 90
comptime RC_BACK_DOTS = 91
comptime RC_BACK_FACTOR = 92
comptime RC_BACK_TURN = 93
comptime RC_BACK_SAMPLE = 94
comptime RC_BACK_WEIGHTS = 95
comptime RC_BACK_SPREAD = 96
comptime RC_BACK_UNSPREAD = 97
comptime RC_BACK_APPRAISE = 98
# a replayed environment's (rl/asked_cells.mojo)
comptime RC_ASK_LAY = 70
comptime RC_ASK_BEGIN = 71
comptime RC_ASK_ACT = 72
comptime RC_ASK_TAKE = 73
comptime RC_ASK_RENEW = 74
comptime RC_ASK_STEPPED = 75
comptime RC_ASK_JUDGE_ACT = 76
comptime RC_ASK_JUDGE_TAKE = 77
comptime RC_ASK_LEFT = 78
comptime RC_ASK_SUM = 79
comptime RC_ASK_BACK = 80
comptime RC_ASK_FORTH = 81
comptime RC_ASK_PAID = 82
comptime RC_ASK_SWEEP = 83

# ---- the forms of RC_SWEEP (a launch's KIND): by which actions a state is valued
comptime SW_BEST = 0
comptime SW_POLICY = 1
comptime SW_TAKEN = 2

# ---- the forms of RC_HELD's neighbours RC_STEP, RC_DESCEND and RC_ALPHA, and of RC_BACK_STEP, are OP_*; of RC_WALK, RC_SAMPLE, RC_ACTOR, RC_PREDICT, RC_EPISODE,
#      RC_THROUGH_JUDGED and the replayed environments' AK_*; of RC_GAE 1 for discounted_returns; of RC_TABLE_TAKE 1 for a unit a cell


@always_inline
def fw(w: RW, field: Int) -> Int:
    """A whole number of the frame."""
    return Int(w[unsafe_offset=field])


@always_inline
def rl_runs(n: Int) -> Int:
    return (n + RL_RUN - 1) // RL_RUN


def agent_off_policy(kind: Int) -> Bool:
    """An agent that learns from a ring of transitions."""
    return kind == AK_DQN or kind == AK_DDPG or kind == AK_TD3 or kind == AK_SAC


def agent_has_critic(kind: Int) -> Bool:
    """An actor and its critics, two networks."""
    return kind == AK_DDPG or kind == AK_TD3 or kind == AK_SAC
