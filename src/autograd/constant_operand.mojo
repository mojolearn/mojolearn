# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPERAND THAT TAKES NO GRADIENT (lane w1097, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md section 10): the weights of
the session's losses and the counts of its count likelihoods. Their kernels write no gradient for them, so a weight that
required one was a constant without a word. The call refuses it, as PyTorch's losses do ("the derivative for 'weight' is not
implemented"), before anything is launched or recorded.

WHICH OPERANDS is the table's (autograd/op_refusals.mojo `op_constant_operand`, audit w1213a), which Program.validate reads
too: a caller names its operation and operand at compile time, and one the table does not hold is not refused.

CARE: two tests of host words, made only by a call that was given such an operand. State: none. Unsafe memory operations:
none."""
from autograd.op_refusals import op_constant_operand
from autograd.tape import Tape, Tensor


def constant_operand[code: Int, k: Int](tape: Tape, t: Tensor, name: StaticString, operand: StaticString) raises:
    """Refuse operand `t`, operand `k` of session operation `code`, called `name`, where the graph is recorded and it
    requires a gradient. The names are literals: a call that is not refused builds no text."""
    comptime if op_constant_operand(code, k):
        if tape.is_recording() and tape.requires_grad(t):
            raise Error(String("ValueError: Session.") + name + ": no derivative with respect to " + operand
                        + " is implemented, and the tensor given requires a gradient. Give it a detached tensor (Session.detach) to use it as a constant")
