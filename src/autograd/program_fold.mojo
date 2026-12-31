# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Lane w1200b (2026-12-31): CONSTANT FOLDING WITH CORRECT INVALIDATION, THE PART THAT NEEDS NO INVALIDATION (item 6 of
# the optimizer's list; what was read, and every way a constant changes: ~/mojolearn-evidence/w1200/proofs.md part G).
#
# WHAT A CONSTANT IS, AND WHY "CORRECT INVALIDATION" IS THE WHOLE QUESTION. A node of a captured program all of whose
# operands are parameters (or such nodes) computes the same words at every run WHILE NO PARAMETER IT READS CHANGES. A
# parameter is read in place, so anything may change one between two calls: an optimizer's step, a fit's update, a
# fit's schedule, load_weights / set_params, a loaded state, an in-place write by the eager session or by another
# program's operation, a freed handle given to another tensor, a move to another device. A fold that misses ONE of
# those writers answers old numbers with no error.
#
# THE FOLD THAT CANNOT BE STALE: INSIDE ONE FIT. Program.fit is one native call that holds its session from its first
# step to its last. Inside it the writers of a parameter are FOUR, each visible to the fit itself (proofs.md G):
#   the update (the trained parameters), the fit's schedule (one parameter, the fit's own), an operation of the
#   program that writes in place (autograd/program_optimize.mojo `_written_values` names every such parameter), and a
#   parameter that is declared state. A node none of whose operands is any of those is constant FOR THE FIT.
# So: the first step computes such a node as recorded and copies its words once (bits: OP_COPY) into a buffer the fit
# owns; every later step of the same fit reads that buffer where it ran the node; the buffers are freed with the fit.
# NOTHING SURVIVES THE FIT: the next fit, and every run, computes again from the parameters as they then are, so no
# writer outside a fit can make a folded value stale, and no version word, no list of the session's writers and no hook
# in another file is needed. The words are the node's own kernel's, so an `identical` build takes the define.
#
# WHAT IS NOT DONE HERE: the fold of a program's DEFAULT RUN across calls. That one does need every writer to bump a
# word a run compares (one word a parameter buffer; autograd/ops_api.mojo and the optimizers' steps): the list of
# writers, each with the test it needs, is proofs.md G and ~/mojolearn-evidence/w1200/for_the_merge.txt item 5.
#
# THE DEFAULT, BY JUDGMENT (Fable, lane w1223, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"; no A/B
# owed): -D MOJOLEARN_GRAPH_CONSTANT_FOLD_OFF=1 ends it. THE REASONING: it removes work and adds none that a step
# repeats: a constant node's launches run in the fit's first step alone (they ran in every step), for ONE bit copy a
# kept constant a FIT; the kept words lie in a buffer of the fit where they lay in a slot of every step's tape. It
# cannot be stale (nothing survives the fit; the four writers a fit has are each excluded by `fold_nodes_of`, and
# each has its check case and fault arm: src/checks/native_tests/autograd_constant_fold.mojo cases 0 to 4). A fit with
# no constant never takes the folding replay: it pays one compare a step (`step_fold.kept > 0`) and the one walk
# where its description is kept. The fold ACROSS CALLS of a program's default run is this file's second half (lane
# w1223: THE PARAMETER VERSIONS, below).
#
# This file holds DATA: which nodes are constant is autograd/program_optimize.mojo `fold_nodes` (declarations only); the
# replay that reads this is autograd/program_runtime.mojo `_replay_values`.
from std.sys.compile import is_defined
from sequence.ops import FP, dummy_ptr
from autograd.rankn import ShapeN

#: a fit's steps read the constants of the fit from kept words (the file's note)
comptime GRAPH_CONSTANT_FOLD = not is_defined["MOJOLEARN_GRAPH_CONSTANT_FOLD_OFF"]()

#: what a node is to a fit's fold (`fold_nodes`): run at every step; constant for the fit and read by a node that is
#: not (or an output): its words are kept; constant and read by constants alone: never run again
comptime FOLD_RUN = 0
comptime FOLD_KEPT = 1
comptime FOLD_INSIDE = 2


trait StepConstants:
    # What the training replay's one body (autograd/program_runtime.mojo `_replay_values`) asks of a fit's constants:
    # `StepFold`, or `NoConstants` for every replay that folds nothing. The body calls these in its folding instance
    # alone (a compile-time Bool), so the other instances hold no call of them.
    def kind(self, node: Int) -> Int:
        ...

    def live(self) -> Bool:
        ...

    def words(self, node: Int) -> FP:
        ...

    def shape(self, node: Int) -> ShapeN:
        ...

    def keep(mut self, node: Int, words: FP, shape: ShapeN):
        ...

    def finish(mut self):
        ...


@fieldwise_init
struct NoConstants(StepConstants):
    """Nothing is folded: no statement of the replay calls it. (One field: a struct with none and methods that change
    it is the form the compile brief asks not to lean on.)"""
    var none: Int

    def kind(self, node: Int) -> Int:
        return FOLD_RUN

    def live(self) -> Bool:
        return False

    def words(self, node: Int) -> FP:
        return dummy_ptr()

    def shape(self, node: Int) -> ShapeN:
        return ShapeN.scalar()

    def keep(mut self, node: Int, words: FP, shape: ShapeN):
        pass

    def finish(mut self):
        pass


struct StepFold(Movable, StepConstants):
    """THE CONSTANTS OF ONE FIT (the file's note). `kinds` by node of the step's description (FOLD_*); the kept words
    and shapes by node, filled by the fit's first step; `is_live` from the end of that step. One owner a fit; the
    buffers are the fit's to free (`hand_over`)."""
    var kinds: List[Int]
    var buffers: List[FP]
    var shapes: List[ShapeN]
    #: how many nodes are FOLD_KEPT (0: the fit folds nothing and never takes the folding replay)
    var kept: Int
    var is_live: Bool
    #: the kept buffers, in the order taken, and how many of them the fit's owner list already holds
    var owned: List[FP]
    var handed: Int

    def __init__(out self):
        self.kinds = List[Int]()
        self.buffers = List[FP]()
        self.shapes = List[ShapeN]()
        self.kept = 0
        self.is_live = False
        self.owned = List[FP]()
        self.handed = 0

    def __init__(out self, var kinds: List[Int]):
        var count = 0
        self.buffers = List[FP]()
        self.shapes = List[ShapeN]()
        for k in range(len(kinds)):  # driver-loop: over the description's nodes, once a fit
            if kinds[k] == FOLD_KEPT:
                count += 1
            self.buffers.append(dummy_ptr())
            self.shapes.append(ShapeN.scalar())
        self.kinds = kinds^
        self.kept = count
        self.is_live = False
        self.owned = List[FP]()
        self.handed = 0

    @always_inline
    def kind(self, node: Int) -> Int:
        return self.kinds[node]

    @always_inline
    def live(self) -> Bool:
        return self.is_live

    @always_inline
    def words(self, node: Int) -> FP:
        return self.buffers[node]

    def shape(self, node: Int) -> ShapeN:
        return self.shapes[node].copy()

    def keep(mut self, node: Int, words: FP, shape: ShapeN):
        """Node `node`'s words of the fit's first step, copied into `words` (a buffer the fit owns), of `shape`."""
        self.buffers[node] = words
        self.shapes[node] = shape.copy()
        self.owned.append(words)

    def finish(mut self):
        """The first step's forward has run every node: from the next step the constants are read."""
        self.is_live = True

    def hand_over(mut self, mut owner: List[FP]):
        """The buffers taken since the last call join the fit's owner list (freed with the fit). One compare a step
        once they are handed."""
        while self.handed < len(self.owned):  # driver-loop: over the kept constants, once a fit
            owner.append(self.owned[self.handed])
            self.handed += 1
