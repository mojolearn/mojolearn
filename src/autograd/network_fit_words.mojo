# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REQUEST of the table "mojolearn.neuralops.network.v1" (core/schema/functions/neuralops_network.json; lane S7, 2027-01-01). A LEAF:
constants only, no import: the route row names the table without compiling the session runtime.

  addresses  N_*, the arrays
  ints       of array k its dtype word at 10 k, its rank at 10 k + 1, its extents from 10 k + 2 on; then I_*
  floats     F_*"""

comptime NETWORK_ABI = "mojolearn.neuralops.network.v1"
#: one more than the last of NETWORK_OP_* and NETWORK_OP_PINO_*, which begin at 1
comptime NETWORK_OPERATION_COUNT = 11
comptime NETWORK_OP_INIT = 1
comptime NETWORK_OP_FIT = 2
comptime NETWORK_OP_EVALUATE = 3
comptime NETWORK_OP_BACKWARD = 4
# (audit lane S7a: the Fourier operator, autograd/pino_fit.mojo)
comptime NETWORK_OP_PINO_INIT = 5
comptime NETWORK_OP_PINO_FIT = 6
comptime NETWORK_OP_PINO_EVALUATE = 7
comptime NETWORK_OP_PINO_BACKWARD = 8
# (lane w1446: a fit's gradient, autograd/program_fit_back.mojo: the fit's request with N_GRAD, the gradient in the last weights)
comptime NETWORK_OP_FIT_BACKWARD = 9
comptime NETWORK_OP_PINO_FIT_BACKWARD = 10
comptime NETWORK_ADDRESSES = 15
comptime NETWORK_INTS = 170
comptime NETWORK_FLOATS = 6

comptime N_WEIGHTS = 0
comptime N_X = 1
comptime N_Y = 2
comptime N_SAMPLE_WEIGHT = 3
comptime N_FUNCTIONS = 4
comptime N_LOWER = 5
comptime N_UPPER = 6
comptime N_COLLOCATION = 7
comptime N_LAYERS = 8        # int64; of a Fourier operator its n_modes
comptime N_BRANCH = 9        # int64
comptime N_DERIVATIVES = 10  # int64
comptime N_Y_DERIVATIVE = 11  # int64
comptime N_GRAD = 12
comptime N_COEFFICIENTS = 13
comptime N_TRUNK = 14        # int64

#: of network_init and pino_init, which take no `weights`, so the int of its dtype word is free: 1, the caller keeps the answers on the device,
#: though it lent no array there (the schema's "device_answers", lane w1448)
comptime I_KEEPS = 0
comptime I_RESIDUAL = 150
comptime I_ACTIVATION = 151  # 0 tanh, 1 sin, 2 silu
comptime I_POINTS = 152
comptime I_SAMPLER = 153     # 0 uniform, 1 latin_hypercube, 2 sobol
comptime I_REFINE_EVERY = 154
comptime I_REFINE_COUNT = 155
comptime I_REFINE_CANDIDATES = 156
comptime I_EPOCHS = 157
comptime I_BATCH_GIVEN = 158
comptime I_BATCH = 159
comptime I_SEED_GIVEN = 160
comptime I_SEED = 161
comptime I_QUANTITY = 162    # 0 the values, 1 the residual
# the Fourier operator's
comptime I_IN_CHANNELS = 163
comptime I_OUT_CHANNELS = 164
comptime I_HIDDEN = 165
comptime I_BLOCKS = 166
comptime I_CHANNEL_MLP = 167  # 0 or 1
comptime I_MLP_SKIP = 168     # autograd/fno_layers.mojo FNO_SKIP_*
comptime I_FNO_SKIP = 169

comptime F_RESIDUAL_WEIGHT = 0
comptime F_CONDITION_WEIGHT = 1
comptime F_RATE = 2
comptime F_LIFTING = 3
comptime F_PROJECTION = 4
comptime F_EXPANSION = 5
