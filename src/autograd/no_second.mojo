# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE REFUSAL THAT SAYS "NO SECOND DERIVATIVE HERE" (audit w1408 of lane w1401, 2026-01-01).

A solver that asks a program's second derivative (usermodel/replay.mojo `second_slots`), or its products J v, which are the
pull of a pull (`push_slots`), may take the product another way, by two gradients or by the Jacobian's rows, where a rule
CANNOT be differentiated a second time: and only there. Every other error (device memory that is gone, a shape, a launch that
failed, a numerical failure inside a function) is the caller's to see. Between the session's unit and the solver's stands the
C interface, which carries a text and nothing else, so the refusal is named IN the text:

  NO_SECOND         the word. `program_slots_second` and `program_slots_push` put it in front of a refusal of the kinds below,
                    and of no other error; usermodel/replay.mojo restates it (`replay_no_second`) and a fall back tests for it
                    alone
  says_no_second    whether an error's text is one of those refusals, by the words each of them is made of:
                      a second derivative through   autograd/pull_recorded.mojo: a further output of the call, several outputs,
                      a product with the Jacobian   a layer's state
                      of a program (J v) through
                      create_graph cannot           autograd/higher_ops.mojo `higher_refusal`, higher_import.mojo,
                      differentiate                 higher_rankn.mojo: an operation with a first-order rule only
                      no backward rule for ..       autograd/higher.mojo, tape.mojo; higher_fused.mojo (no recorded ..)
                      second derivatives through    autograd/higher_fused.mojo (kl_div's target)
                      has no derivative rule        autograd/function_node.mojo `fn_refusal_text`, `fn_guard_text`: a function
                                                    inside a rule without a rule in an argument that now moves, or whose rule
                                                    does not hold at these numbers
                      cannot carry a gradient       the same file, `fn_cell_refusal`
                      no derivative with respect    autograd/constant_operand.mojo
                      the .. has no derivative      autograd/wide.mojo, pair_adjoint.mojo (the row adjoint's is gone, lane
                                                    w1453: row_adjoint.mojo writes itself as recorded operations)
                      no gradient is defined        autograd/nn_scatter.mojo

A new refusal of this kind is given one of these phrases, or its phrase is added here. ONE THAT IS FORGOTTEN FAILS LOUDLY: the
solve ends with the refusal's own words, which name the operation; it is never answered by another method unsaid.

WHAT IS NOT ONE, though it may hold such words: an error of a rule's backward, which carries what it may mean AND the error
itself (autograd/nn_cbw.mojo `CbwOp.failed`, joined by "The error: "): the error may be any.

CARE: read on the way out of a refused call alone. No state, no launch. Unsafe memory operations: none."""

#: the word that names the refusal (usermodel/replay.mojo NO_SECOND_HERE, restated there)
comptime NO_SECOND = "no second derivative here: "
comptime _CLASS = "ValueError: "


def says_no_second(text: String) -> Bool:
    """Whether the error `text` is a refusal of a second derivative (module note)."""
    if text.find("The error: ") >= 0:
        return False
    var said: List[String] = [
        String("a second derivative through "),
        String("a product with the Jacobian of a program (J v) through "),
        String("create_graph cannot differentiate"),
        String("no backward rule for operation kind"),
        String("no recorded backward rule for operation kind"),
        String("second derivatives through "),
        String("has no derivative rule"),
        String("cannot carry a gradient"),
        String("no derivative with respect to "),
        String("the wide operation has no derivative"),
        String("the pair adjoint has no "),
        String("no gradient is defined through "),
    ]
    for k in range(len(said)):  # small-loop(the phrases, on the way to an error)
        if text.find(said[k]) >= 0:
            return True
    return False


def no_second_text(text: String) -> String:
    """The refusal `text` with the word that names it in front, its class first as every refusal's is."""
    if text.startswith(_CLASS):
        var rest = String(text[byte=_CLASS.byte_length():])
        return String(_CLASS) + NO_SECOND + rest
    return String(_CLASS) + NO_SECOND + text
