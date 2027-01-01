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
# THE FOLD ACROSS RUNS (lane w1223, 2026-12-31; the reading: ~/mojolearn-evidence/w1223/fold_across_calls.md).
# ACROSS PUBLIC CALLS IT IS NOT BUILT, AND HERE IS EXACTLY WHY. A fold that outlives a call needs ONE place every write
# of a parameter's words passes, or it answers old numbers with no error. There is no such place that costs the
# unoptimized path nothing:
#   (1) THE SESSION HAS NONE. A parameter's words are written by statements that call the executor directly from the
#       session's operations, the fit's update, the schedule's write, the optimizers, the loaders and the in-place
#       operations (lane w1218 listed them: ~/mojolearn-evidence/w1218/next/fold_across_calls.md); `steps_forget` is the
#       step operations' own word and three of the four `written_in_place` sites do not call it.
#   (2) THE EXECUTOR'S ENTRIES ARE ONE PLACE, AND THEY COST EVERY LAUNCH. Every device write is a launch, an upload, a
#       copy or a fill, and those entries exist (sequence/exec.mojo, exec_device.mojo: the execution profile's hooks
#       stand at each). But the executor is not told which of a launch's twelve pointer slots a kernel writes, so the
#       only word it can keep is "something ran", bumped at EVERY entry: one more store a launch for every caller of
#       the product, whether a program is ever run twice or not. Every hook there is behind `enabled` today; none keeps
#       a word unconditionally. That is a cost on the unoptimized path, which is refused (AGENTS.md Care).
#   (3) THE DOORS ARE NOT ONE PLACE. A session is reached through eight constructions of its pointer (the registry's
#       `ops_session`, the member's `_session_ptr`, `session_at`, and five reads of another session's address), and
#       three product owners hold a session by value (autograd/scvi_model.mojo, mamba/impl/mamba_block_program.mojo,
#       sequence/cnn_classifier_program.mojo) and call it with no door at all.
# So the widest fold that IS provable is the one whose writers are all inside one native call that holds the session:
# a FIT (above) and a LOOP (lane w1233: a loop's constants are run once in the loop's own storage and read from there,
# autograd/program_control.mojo `LoopConstants`: no buffer of the call, no copy; its native check, with the count of
# the constant's launches and a component that writes a weight in place: src/checks/native_tests/
# autograd_loop_constants.mojo): autograd/program_control.mojo `_loop_fold` gives a while_loop's body and its condition
# the same DECISION (`fold_nodes`) for the length of the loop's call; the writers of that call are read and stated
# there, and nothing survives it. Its verify lane: identity.w1223.loop-constant-kept. (Lane w1233's audit: this note
# named "the loop's cases" of autograd_constant_fold.mojo, which that file never held; the check is the one above.)
#
# THE DEFAULT, BY JUDGMENT (Fable, lane w1223, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"; no A/B
# owed): -D MOJOLEARN_GRAPH_CONSTANT_FOLD_OFF=1 ends it. THE REASONING: it removes work and adds none that a step
# repeats: a constant node's launches run in the fit's first step alone (they ran in every step), for ONE bit copy a
# kept constant a FIT; the kept words lie in a buffer of the fit where they lay in a slot of every step's tape. It
# cannot be stale (nothing survives the fit; the four writers a fit has are each excluded by `fold_nodes_of`, and
# each has its check case and fault arm: src/checks/native_tests/autograd_constant_fold.mojo cases 0 to 4; a call's: case 5). A fit with
# no constant never takes the folding replay: it pays one compare a step (`step_fold.kept > 0`) and the one walk
# where its description is kept. (Lane w1233: the kept buffer is taken unfilled, so the fit pays the one copy and no
# fill of zeros before it. The fold ACROSS CALLS of a default run is not built: THE FOLD ACROSS RUNS, above, says why;
# this note pointed at a section "THE PARAMETER VERSIONS, below" that the file does not hold.)
#
# A CALL OF A LIBRARY FUNCTION (lane w1376, 2026-12-31). The fold read the session's own tensor operations and stopped
# at a call (code 310), so a factorization, a window or a special function of weights the fit does not train ran at
# every step. Such a call is a constant of the fit under the rule above, with two more things to prove, each stated
# where it is decided (autograd/program_optimize.mojo `fold_nodes_stamped`, A CALL): that two equal calls answer equal
# words (the function's row declares "repeatable": the stamp), and that the kept words are float words (a call's words
# do not say what it answers; who reads its value does: `_calls_read_as_floats`). The replay is unchanged: a kept call
# is a kept node like any other. THE DEFAULT: under the merge's word (autograd/program_calls.mojo GRAPH_FUNCTION_MERGE,
# off until the run that checks the rows' declarations): the premise is the same, so no second switch is made. A build
# without that word asks the front nothing and decides every node as before. The check: case 5 of
# src/checks/native_tests/autograd_constant_fold.mojo, the decision by hand with the stamps given.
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
        # (lane w1267: the two lists are filled as locals and moved in, so no method of a field is called on a `self`
        # whose other fields are not yet set; the same appends, once a fit)
        var count = 0
        var buffers = List[FP](capacity=max(len(kinds), 1))
        var shapes = List[ShapeN](capacity=max(len(kinds), 1))
        for k in range(len(kinds)):  # driver-loop: over the description's nodes, once a fit
            if kinds[k] == FOLD_KEPT:
                count += 1
            buffers.append(dummy_ptr())
            shapes.append(ShapeN.scalar())
        self.buffers = buffers^
        self.shapes = shapes^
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
