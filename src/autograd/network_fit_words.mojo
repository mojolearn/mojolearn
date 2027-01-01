# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of the table "mojolearn.neuralops.network.v1" (core/schema/functions/neuralops_network.json; lane S7, 2027-01-01). A LEAF:
constants only, no import: the route row names the table without compiling the session runtime.

  addresses  N_*, the arrays
  ints       of array k its dtype word at 10 k, its rank at 10 k + 1, its extents from 10 k + 2 on; then I_*
  floats     F_*"""

comptime NETWORK_ABI = "mojolearn.neuralops.network.v1"
#: one more than the last of NETWORK_OP_*, which begin at 1
comptime NETWORK_OPERATION_COUNT = 5
comptime NETWORK_OP_INIT = 1
comptime NETWORK_OP_FIT = 2
comptime NETWORK_OP_EVALUATE = 3
comptime NETWORK_OP_BACKWARD = 4
comptime NETWORK_ADDRESSES = 14
comptime NETWORK_INTS = 154
comptime NETWORK_FLOATS = 3

comptime N_WEIGHTS = 0
comptime N_X = 1
comptime N_Y = 2
comptime N_SAMPLE_WEIGHT = 3
comptime N_FUNCTIONS = 4
comptime N_LOWER = 5
comptime N_UPPER = 6
comptime N_COLLOCATION = 7
comptime N_LAYERS = 8        # int64
comptime N_BRANCH = 9        # int64
comptime N_DERIVATIVES = 10  # int64
comptime N_Y_DERIVATIVE = 11  # int64
comptime N_GRAD = 12
comptime N_COEFFICIENTS = 13

comptime I_RESIDUAL = 140
comptime I_ACTIVATION = 141  # 0 tanh, 1 sin, 2 silu
comptime I_POINTS = 142
comptime I_SAMPLER = 143     # 0 uniform, 1 latin_hypercube, 2 sobol
comptime I_REFINE_EVERY = 144
comptime I_REFINE_COUNT = 145
comptime I_REFINE_CANDIDATES = 146
comptime I_EPOCHS = 147
comptime I_BATCH_GIVEN = 148
comptime I_BATCH = 149
comptime I_SEED_GIVEN = 150
comptime I_SEED = 151
comptime I_QUANTITY = 152    # 0 the values, 1 the residual

comptime F_RESIDUAL_WEIGHT = 0
comptime F_CONDITION_WEIGHT = 1
comptime F_RATE = 2
