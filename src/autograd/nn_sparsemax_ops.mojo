# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE KERNEL BODIES OF SEQUENTIAL'S LAYER sparsemax (autograd/nn_sparsemax.mojo): a row a thread, the row's projection onto the probability
# simplex and its gradient. The arithmetic is core/simplex_line.mojo's, the one body mojolearn.cvxlayers' functions of the name run too. Shared
# by HostExec and DeviceExec through sequence/dispatch.mojo. Codes OP_SMX_FIRST .. OP_SMX_LAST (7850 .. 7859).
from sequence.ops import Args
from core.d64_words import D64_ONE
from core.simplex_line import simplex_line, simplex_line_pull

comptime OP_SMX_FWD = 7850
comptime OP_SMX_VJP = 7851
comptime OP_SMX_FIRST = 7850
comptime OP_SMX_LAST = 7859


@always_inline
def apply_nn_sparsemax[OP: Int](t: Int, a: Args):
    """Row t of i0 numbers. OP_SMX_FWD: p0 the scores, p1 the probabilities. OP_SMX_VJP: p0 the probabilities, p1 the gradient in them, p2 the
    gradient in the scores."""
    comptime if OP == OP_SMX_FWD:
        simplex_line(a.p0, a.p1, t * a.i0, 1, a.i0, D64_ONE)
    elif OP == OP_SMX_VJP:
        simplex_line_pull(a.p0, a.p1, a.p2, t * a.i0, 1, a.i0)
