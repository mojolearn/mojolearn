# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH ERRORS OF A SECOND DERIVATIVE A SOLVER MAY ANSWER BY ANOTHER METHOD (audit w1408; src/autograd/no_second.mojo): the
session names the refusals that say a rule cannot be differentiated a second time, and no other error; the solvers' fall
backs (optimize/asked_search.mojo, lsq_asked.mojo, roots_asked.mojo) test for that name alone
(usermodel/replay.mojo `replay_no_second`).

  the refusals    made by the functions that make them (autograd/higher_ops.mojo, function_node.mojo), or as they stand where they
                  are raised: each is named, and its own words stay
  other errors    memory, a shape, a launch, a failure inside a rule's backward (which holds the words of a refusal AND the
                  error itself): none is named, so each ends the solve as it is

WHAT A FAULT CHANGES: with every error named (arm w1408-any-error-named) a device that is out of memory would be answered by
differences of gradients. Light: a handful of texts. Serial: nothing to split."""
from std.testing import TestSuite
from autograd.data_ops import DROPOUT
from autograd.function_node import fn_guard_text, fn_refusal_text
from autograd.higher_ops import higher_refusal
from autograd.no_second import no_second_text, says_no_second
from checks.native_tests.testsuite_base import require
from usermodel.replay import replay_no_second


def _as_the_solver_reads(text: String) -> Bool:
    """What `program_slots_second` raises for an error of this text, read by the solver's side."""
    var told = text.copy()
    if says_no_second(text):
        told = no_second_text(text)
    return replay_no_second(told)


def test_a_refusal_of_a_second_derivative_is_named() raises:
    var texts: List[String] = [
        higher_refusal(DROPOUT),
        fn_refusal_text(String("ot.plan_vjp")),
        fn_guard_text(String("linalg.eigh"), String("two eigenvalues are equal")),
        String("ValueError: a second derivative through the function 'linalg.eigh' is not served: its derivative rule reads"),
        String("ValueError: a product with the Jacobian of a program (J v) through a custom operation of 2 outputs"),
        String("autograd: create_graph cannot differentiate a second time through the trigamma"),
        String("autograd: no backward rule for operation kind 7"),
        String("ValueError: ops: the row adjoint has no derivative"),
    ]
    for k in range(len(texts)):  # small-loop(the refusals)
        require(_as_the_solver_reads(texts[k]), "a refusal is not named: " + texts[k])
    var named = no_second_text(texts[3])
    require(named.startswith("ValueError: no second derivative here: a second derivative through the function 'linalg.eigh'"),
            "the class stands first, then the name, then the refusal's own words: " + named)


def test_any_other_error_is_not() raises:
    var texts: List[String] = [
        String("CUDA call failed: CUDA_ERROR_OUT_OF_MEMORY (out of memory)"),
        String("ValueError: linalg.solve: a is singular"),
        String("ValueError: the output has shape (2,); its lent slot holds 1 values"),
        String("RuntimeError: mojolearn: the library holds no session of this number"),
        String("tensor has no gradient: run backward from an output that depends on it"),
        String("autograd: internal: an active node has no recorded gradient"),
        String("ValueError: backward: the function 'f' has no derivative rule at a singular system. The error: out of memory"),
        String(""),
    ]
    for k in range(len(texts)):  # small-loop(the errors)
        require(not _as_the_solver_reads(texts[k]), "an error that is no refusal is named as one: " + texts[k])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
