# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Bayesian sampling GPU image's typed-table words (lane typed-core-L8 wave 5), apart from the entry so the host
doors (bindings/bayes_mcmc_door.mojo, bindings/bayes_diag_door.mojo) read them without importing the device bodies.

  BAYES_OP_DEVICE_RUN   a [request words address]  p [word count]  -> 0  (bayes/run.mojo words, bayes/device.mojo)
  BAYES_OP_DEVICE_DIAG  a [request words address]  p [10]          -> 0  (bindings/bayes_diag_door.mojo `_DIAG_WORDS`:
                        which, method, relative, draws address, chains, draws, parameters, answers address, then
                        the ESS probability words q_low, q_high as binary64 bits (bayes/diagnostics.mojo
                        `ess_prob_words`); bayes/native_entry.mojo `_bayes_diag_words`, bayes/diag_device.mojo)"""

comptime BAYES_NATIVE_ABI = "mojolearn.bayes.v1"
comptime BAYES_NATIVE_COUNT = 2
comptime BAYES_OP_DEVICE_RUN = 0
comptime BAYES_OP_DEVICE_DIAG = 1
