# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a sequential-models request on the device column (lane nf-particle-hmm, 2026-12-01): the GPU binding's
typed table (seqmc/native_entry.mojo). The same words as seqmc/run.mojo `run_host`, read by the same readers; the models' device files run
them. Module state: the DeviceContext slot of seqmc/hmm_device.mojo (the particle filter uses the same slot)."""
from seqmc.words import WordReader
from seqmc.hmm_run import HmmRequest, RUN_HMM_FIT, RUN_HMM_VITERBI
from seqmc.hmm_device import hmm_device
from seqmc.pf_run import PfRequest, RUN_PF_FILTER
from seqmc.pf_device import pf_device


def run_device(address: Int, count: Int) raises:
    var reader = WordReader(address, count)
    var op = reader.op()
    if op >= RUN_HMM_FIT and op <= RUN_HMM_VITERBI:
        hmm_device(HmmRequest.read(op, reader))
        return
    if op == RUN_PF_FILTER:
        pf_device(PfRequest.read(reader))
        return
    raise Error("RuntimeError: unknown sequential-models request " + String(op))
