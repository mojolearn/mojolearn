# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's x_sequence glue entry: every operation of core/xseq_entry_table.mojo runs
`sequence/xseq_glue.mojo` on `HostExec`.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.xseq_entry_table import xseq_glue_check_spans, xseq_glue_ints, xseq_glue_floats
from sequence.exec import HostExec
from sequence.xseq_glue import xseq_glue_run


def x_sequence_glue_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The host glue entry (core/xseq_entry_table.mojo). Writes the body's result to `result`; a refusal goes to
    `sink` in the body's own words."""
    try:
        xseq_glue_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var ex = HostExec()
        var value = xseq_glue_run(ex, operation, xseq_glue_ints(aa, na), xseq_glue_ints(pp, np),
                                  xseq_glue_floats(ff, nf))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
