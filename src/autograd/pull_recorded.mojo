# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PULL OF A GRAPH THAT HOLDS CUSTOM NODES, RECORDED (lane w1261, 2026-12-31: the statements stood in
autograd/program_slots_push.mojo; lane w1401 gave them the word BOUND; lane w1418, 2027-01-01, made them METHODS OF THE
SESSION, autograd/ops_api.mojo `OpsSession._pull_recorded`, `_rule_recorded`, `_saved_of_graph`, because two more
callers need them that stand inside the session's own file and cannot name a module that imports it: a recorded
backward of a graph that holds a custom node (`backward_recorded_rules`: create_graph=True through a function of the
library) and the pull of a program as one operation (`_pull_node`; autograd/program_pull.mojo). This module keeps the
one door the callers outside the session's file had, and what the pull IS:

WHY. No function of the library has a forward rule: a function node's derivative is its backward program
(autograd/nn_cbw.mojo: one custom node, CUSTOM + NN_CBW_TAG, whose rule is a captured program of session operations).
The tape's recorded backward (autograd/higher.mojo) knows tape kinds alone. What the session's methods are is the
missing piece: a custom node's rule RUN AS RECORDED OPERATIONS (`_rule_recorded`), where the first-order backward runs
it unrecorded on a scratch tape (`OpsSession._cbw_apply`).

  _pull_recorded[E, BOUND]   the pull of a seed through the graph of an output, every VJP a recorded operation

BOUND, a compile-time word:
  False   a rule's saved tensors are CONSTANTS (leaves over the saved words). All a product J v needs: the pull is then
          differentiated in its SEED alone (the double pull). The statements lane w1261 wrote.
  True    A TRUE SECOND DERIVATIVE (lane w1401): each saved tensor is the tensor of the graph it is (`_saved_of_graph`:
          the node's own answer, one of its inputs, or, lane w1418, the value the rule's forward program made of them,
          made again as recorded operations), so the recorded pull moves with the graph's inputs, and a backward of it
          is the derivative of the gradient: a Hessian's product, the gradient of a gradient.

WHAT IS SERVED: a graph every differentiated node of which is a tape kind the recorded backward knows
(autograd/higher.mojo `lower_vjp`: the arithmetic, the elementary maps, matmul, the sums, reshape, transpose, clamp) or a
function node whose rule's backward program is built of such operations and of function nodes that have a rule (a
function node inside a rule is bound with its own rule, so a second backward passes through it).
WHAT IS REFUSED, in the engine's own words: a node of a kind with a first-order rule only
(autograd/higher_ops.mojo `higher_refusal`), a function without a rule (its backward program's one node raises, naming
it), a custom operation of several outputs, a rule that reads a layer's state; and with BOUND a value a rule reads that
was made through a function without a rule in an argument that moves (a further output or a fitted attribute that has
none: the backward that follows names it).

THE WALK IS autograd/higher.mojo `backward_recorded_to`'s (reverse creation order, the first contribution a node's
gradient and each later one added to it: the canonical order), with the custom node's case; every tape kind goes to
that module's `lower_vjp`. It writes no leaf's stored gradient.

CARE: reached by a call that asks a product J v or a second derivative, never by a first-order backward. One call
through this door where the statements stood. STATE: none. UNSAFE MEMORY OPERATIONS: none of its own (the session's
methods make the pointers from a record's saved storage)."""
from sequence.exec_trait import Exec
from autograd.ops_api import OpsSession
from autograd.tape import Tensor


def _pull_recorded[E: Exec & Movable & Deinitable, BOUND: Bool](
    mut s: OpsSession[E], output: Tensor, seed: Tensor, mut temps: List[Int],
) raises -> List[Int]:
    """The pull of `seed` (the output's shape) through the graph of `output`, RECORDED: by node of the graph as it stood
    at the call, the node that holds its gradient (-1: none reaches it). Module note THE WALK. BOUND: whether a custom
    node's saved tensors are the graph's own (the recorded pull is then a function of the inputs too). Every value that
    requires a gradient is walked, and the graph's values keep their flags (the session's method offers a narrowing
    and a form for a caller that asks the pull in its seed alone: neither is asked here)."""
    return s._pull_recorded[BOUND](output, seed, temps, List[Bool](), False)
