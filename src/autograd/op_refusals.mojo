# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SESSION'S OPERATION REFUSES, STATED ONCE (audit w1213a, 2026-12-31): the table the refusals themselves read, and
Program.validate too (autograd/op_facts.mojo, autograd/program_validate.mojo), so that a report cannot say otherwise than
the call does. A row taken away takes the refusal away with it.

  op_constant_operand   the operands no derivative is implemented for: refused where the session records and the tensor
                        requires a gradient. Read at compile time by `constant_operand` (autograd/constant_operand.mojo),
                        whose callers name their operation and operand
  op_scatter_ruled      the reductions of scatter_nd that have a derivative (autograd/nn_scatter.mojo)
  op_draws              the random draws, whose backward is refused (autograd/ops_api.mojo `_special_op`, `_drawn`)
  op_inference_only     the operations a recording session refuses (autograd/ops_api.mojo `_linear15`, `_generation_op`,
                        `_ruled_generation_op`)
  op_gpu_only           the operations a CPU session refuses (the same file, the two last arms of `_linear15` and
                        `_ruled_generation_op`: a host build compiles no kernel of them)

CARE: compares of host words. The first is decided at compile time; the others stand behind the test that already stood at
the site (the session records; a draw's code), so no call that is served asks more than it did. A leaf: no import. No
state. Unsafe memory operations: none."""

#: what the refusals say after the operation's name
comptime INFERENCE_ONLY_WORDS: StaticString = " runs in an inference session (Session(record=False))"
comptime DRAW_WORDS: StaticString = "its answer is a random draw, which has no derivative in its parameters"


@always_inline
def op_constant_operand(code: Int, k: Int) -> Bool:
    """Whether operand `k` of operation `code` takes no gradient and is refused when it requires one: the classes and the
    weights of the losses, the counts of the count likelihoods. (28 cross_entropy, 175 its general form: input, classes,
    weights; 95 a weighted loss, 168 nll_loss, 170 binary cross-entropy, 184 .. 186 the losses on class probabilities:
    input, target, weights; 243 .. 245 the likelihoods: counts, parameters.)"""
    if code == 28 or code == 175:
        return k >= 1
    if code == 95 or code == 168 or code == 170 or (code >= 184 and code <= 186):
        return k >= 2
    return code >= 243 and code <= 245 and k == 0


@always_inline
def op_scatter_ruled(reduction: Int) -> Bool:
    """Whether scatter_nd's reduction has a derivative: none (0) and add (1) have, mul, min and max have not
    (autograd/nn_scatter_ops.mojo SCT_ND_*)."""
    return reduction == 0 or reduction == 1


@always_inline
def op_draws(code: Int) -> Bool:
    """The draws of the special functions' family: gamma, Poisson and Bernoulli samples."""
    return code >= 246 and code <= 248


@always_inline
def op_gpu_only(code: Int) -> Bool:
    """The fixed15 head, beam search and the pick under generation rules."""
    if code == 89:
        return True
    return code >= 280 and code <= 282


@always_inline
def op_inference_only(code: Int) -> Bool:
    """The token picks (85, 86), the fixed15 head (89), beam search and the pick under generation rules (280 .. 282)."""
    return code == 85 or code == 86 or code == 89 or (code >= 280 and code <= 282)
