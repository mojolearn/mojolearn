# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEQUENTIAL-MODELS HOST COLUMN'S TYPED ENTRY (lane N-SEQSS, pass 3 wave 1; docs/plans/C_LIBRARY_PASS3_SPEC.md
4.4 "for the Ed families a host typed entry over the existing `run_host(address, count)` is written first"): one
operation, RUN of one hidden-Markov-model or particle-filter request on the host cores (seqmc/words.mojo words,
seqmc/run.mojo `run_host`: the body the Python door's `seq_run` calls for the host column with the GIL released),
with the descriptor signature of the GPU image's table (seqmc/native_entry.mojo `seqmc_native_v1`), so the C library's
route row names one entry form on either column (core/member_route_rows_p3seqss.mojo). Request: a [words address],
p [word count]; the entry answers 0. A refusal propagates as the native error: the same words. RUN only: no Python
object, no Python import, no state. Not split across cores here: `run_host` splits the sequences and particles over
the host's cores inside (seqmc/hmm_run.mojo `tasks_for`, seqmc/pf_run.mojo)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from seqmc.run import run_host
from seqmc.native_abi import SEQMC_OP_DEVICE_RUN


def seqmc_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation != SEQMC_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("seqmc native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        run_host(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
