# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequential-models GPU image's typed-table words (lane typed-core-L8 wave 5), apart from the entry so the host
door (bindings/seqmc_unpack.mojo) reads them without importing the device bodies.

  SEQMC_OP_DEVICE_RUN  a [request words address]  p [word count]  -> 0  (seqmc/words.mojo words, seqmc/device.mojo
                       `run_device`: a hidden-Markov-model or particle-filter request)"""

comptime SEQMC_NATIVE_ABI = "mojolearn.seqmc.v1"
comptime SEQMC_NATIVE_COUNT = 1
comptime SEQMC_OP_DEVICE_RUN = 0
