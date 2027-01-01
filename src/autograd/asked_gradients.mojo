# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL THAT ANSWERS GRADIENTS WRITES, AND WHAT IT COMPUTES (lane w1194, 2026-12-30; the design and the proofs:
~/mojolearn-evidence/w1194/higher_order.md). Session.vjp, .jvp and .hvp (autograd/ops_api.mojo) answer products with the
derivative of a graph with respect to the tensors they are ASKED about; they run the tape's own backward for it, once or
twice. Two things that backward does are not theirs:

1. IT WRITES THE STORED GRADIENTS. `StoredGradients`, in every build: a leaf's stored gradient is what `backward` adds to
   and `grad` reads, and a call of vjp between two backwards left its product there, so the next backward added to it.
   While the call runs, every trainable leaf that holds a gradient writes to storage of the call's own; when it ends, each
   has its gradient back, one that had none has none, and `grad_tensor` reads the recorded gradients it read before.
2. IT DIFFERENTIATES EVERY TRAINABLE LEAF. `AskedOnly`, THE DEFAULT in every build (it removes work only; the off switch
   is -D MOJOLEARN_GRAPH_ASKED_GRADIENTS_ONLY_OFF=1: docs/apple-fast/EXPERIMENTS.md): while the call runs, a value that
   depends on no asked tensor requires no gradient. The tape then runs no backward launch into it.
   WHY IT IS A DEFAULT WITHOUT A MEASUREMENT (the read of lane w1201; class R of the graph passes: a subset of the same
   operations in the same order, no kernel of its own). (1) While narrowed, the graph is the one the caller would have
   recorded with the unasked leaves made constants: the tape's own backward runs on it, launching the VJPs of the values
   on the way and no other, in the same reverse creation order. (2) Every term of an asked gradient is still written by
   the launch that wrote it, on the same words, and added in the same order (the paragraph below). (3) The one launch
   that changes form is a linear or matmul node's pair of products, which becomes the wanted product alone when the other
   operand is off the way: the body that product runs one thread a cell, in a `fast` build possibly on another route.
   THE WORDS ARE THE SAME. Let N be the asked tensors and every value that depends on one. A gradient reaches an asked
   tensor only along values of N (a value outside N has no asked tensor above it, so nothing its backward writes is read on
   the way to one). The gradient of a value of N is the sum of the terms of its readers that the output depends on; a
   reader of a value of N is itself in N, so every term is still written, by the same launch on the same words, and the
   terms are added in the readers' creation order, which nothing here changes. What is no longer run wrote gradients of
   values outside N alone. (Which kernel runs a product may follow from how many of its operands are asked: a pair of
   products in one launch, a product alone. In an `identical` build each writes the same chain a word: autograd/tape.mojo
   AUTOGRAD_PAIR pairs two products only where neither takes the tile, each range of the one launch being the body its
   own launch runs, and every route of a product folds through the one `gemm_dot`, which the host column's equality with
   every device already holds every route to. It is also what the tape has always run for a first layer, whose input is
   a constant.)
   The second backward of jvp is asked about its seed alone: the terms through the function's inputs, which are a whole
   second derivative, are not computed.

A RECORDED backward whose answer is differentiated again (vjp with create_graph) keeps every value's flag, for the later
backward may be asked about any leaf: `asked_flags` says which values lie on the way, and autograd/higher.mojo
`backward_recorded_to` records no operation into the others.

CARE: two walks over the graph's nodes a call (one a narrowing, one for the stored gradients; as the backward's own first
walk), none for a session that never calls these three; no launch. A leaf that holds a gradient lends the call one buffer
of its size, tape storage kept until the next reset (a call records a second graph of several such buffers anyway); a
leaf that holds none lends nothing. State: none. Unsafe memory operations: none (the buffers are the tape's, by its own pointers)."""
from std.sys.compile import is_defined
from sequence.exec_trait import Exec
from autograd.tape import Tape, Tensor, _Node
from autograd.ops import LEAF

comptime ASKED_GRADIENTS_ONLY = not is_defined["MOJOLEARN_GRAPH_ASKED_GRADIENTS_ONLY_OFF"]()


def asked_flags(tape: Tape, asked: List[Tensor]) raises -> List[Bool]:
    """By node of the current graph: whether it is one of `asked` or depends on one."""
    var on_the_way = List[Bool](length=len(tape._nodes), fill=False)
    for k in range(len(asked)):  # driver-loop: over the call's tensors
        on_the_way[tape._check(asked[k])] = True
    for i in range(len(tape._nodes)):  # driver-loop: over graph nodes, creation order (operands before their readers)
        if on_the_way[i]:
            continue
        var start = tape._nodes[i].start
        for edge in range(tape._nodes[i].count):  # driver-loop: over node inputs
            if on_the_way[tape._parents[start + edge]]:
                on_the_way[i] = True
                break
    return on_the_way^


def goes_on(tape: Tape, active: List[Bool], i: Int) -> Bool:
    """Whether an input of node i is active: a node without one ends a recorded walk, as a leaf does (lane w1439).
    An ASKED tensor that is itself computed is active while none of its inputs is (`asked_flags` marks it and what
    depends on it): its own rule is then neither needed nor run, and a kind without a recorded rule refuses nothing.
    Asked where a recorded walk is about to refuse a kind or to run a custom node's rule, never a tape kind's node."""
    var n = tape._nodes[i]
    for e in range(n.count):  # driver-loop: over node inputs
        if active[tape._parents[n.start + e]]:
            return True
    return False


struct AskedOnly(Movable):
    """The values a call has taken out of its backwards (module note, 2). `narrow` before a backward, again before a second
    one asked about fewer tensors; `give_back` when the call ends, whether it raised or not. With the off switch both do
    nothing."""
    var off: List[Int]

    def __init__(out self):
        self.off = List[Int]()

    def narrow(mut self, mut tape: Tape, output: Tensor, asked: List[Tensor]) raises:
        """Before a backward from `output` that is read at `asked` alone. An output that depends on none of them keeps the
        graph as it is: what the backward answers there (zeros at a leaf, a refusal at a computed tensor) is its own."""
        comptime if ASKED_GRADIENTS_ONLY:
            var on_the_way = asked_flags(tape, asked)
            if not on_the_way[tape._check(output)]:
                return
            for i in range(len(on_the_way)):  # driver-loop: over graph nodes
                if tape._nodes[i].requires_grad and not on_the_way[i]:
                    tape._nodes[i].requires_grad = False
                    self.off.append(i)
        return

    def give_back(mut self, mut tape: Tape):
        for k in range(len(self.off)):  # driver-loop: over the graph nodes taken out
            var i = self.off[k]
            if i >= len(tape._nodes):
                continue  # (a recorded backward that refused dropped it)
            tape._nodes[i].requires_grad = True
            if tape._nodes[i].op != LEAF:
                # (the call's backward put every value back on its own buffer, whose words may be another backward's)
                tape._nodes[i].grad_ready = False
        self.off.clear()


struct StoredGradients(Movable):
    """The stored gradients of the graph's trainable leaves while a call computes others (module note, 1): `put_aside`
    before its first backward, `give_back` when it ends, whether it raised or not."""
    var at: List[Int]
    var nodes: List[_Node]
    var recorded: List[Int]
    var recorded_live: Bool

    def __init__(out self):
        self.at = List[Int]()
        self.nodes = List[_Node]()
        self.recorded = List[Int]()
        self.recorded_live = False

    def put_aside[E: Exec](mut self, mut tape: Tape, mut ex: E) raises:
        self.recorded_live = tape._recorded_live
        swap(self.recorded, tape._grad_node)
        tape._recorded_live = False
        for i in range(len(tape._nodes)):  # driver-loop: over graph nodes
            var n = tape._nodes[i]
            if n.op != LEAF or n.inferred or not n.requires_grad:
                continue
            self.at.append(i)
            self.nodes.append(n)
            if n.grad_ready:
                # storage of the call's own: the leaf's stays as it is
                var own = tape.reserve(ex, n.rows * n.cols)
                tape._nodes[i].grad = own
                tape._nodes[i].own_grad = own

    def give_back(mut self, mut tape: Tape):
        for k in range(len(self.at)):  # driver-loop: over the graph's trainable leaves
            var i = self.at[k]
            tape._nodes[i].grad = self.nodes[k].grad
            tape._nodes[i].own_grad = self.nodes[k].own_grad
            tape._nodes[i].grad_ready = self.nodes[k].grad_ready
            tape._nodes[i].grad_preact = self.nodes[k].grad_preact
        self.at.clear()
        self.nodes.clear()
        swap(self.recorded, tape._grad_node)
        tape._recorded_live = self.recorded_live
