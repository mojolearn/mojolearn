# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a sequential-models request on the host column (lane nf-particle-hmm, 2026-12-01): the request's
operation word picks the model (seqmc/hmm_run.mojo, seqmc/pf_run.mojo). The device column is seqmc/device.mojo
`run_device`, the same words through the same readers. No Python object, no module state."""
from seqmc.words import WordReader
from seqmc.hmm_run import HmmRequest, hmm_host, RUN_HMM_FIT, RUN_HMM_VITERBI
from seqmc.pf_run import PfRequest, pf_host, RUN_PF_FILTER


def run_host(address: Int, count: Int) raises:
    var reader = WordReader(address, count)
    var op = reader.op()
    if op >= RUN_HMM_FIT and op <= RUN_HMM_VITERBI:
        hmm_host(HmmRequest.read(op, reader))
        return
    if op == RUN_PF_FILTER:
        pf_host(PfRequest.read(reader))
        return
    raise Error("RuntimeError: unknown sequential-models request " + String(op))
