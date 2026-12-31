# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Lane w1200 (2026-12-31): THE STEP RECORD, and the memory plan of a training step that is carried out from it.
#
# ONE DESCRIPTION OF THE WHOLE STEP THAT EVERY PASS READS (the design: ~/mojolearn-evidence/w1200/step_record.md). A
# step of Program.fit is: the FORWARD (the description's nodes on a recording tape), the LOSS (on the outputs), the
# BACKWARD (the tape's; of the forward's values it reads what autograd/op_declared.mojo `op_backward_reads` names) and
# the UPDATE (it reads gradients and parameters and writes the trained parameters in place). `StepRecord` says, for every
# value of the forward, what the rest of the step does with it: whether a gradient may flow through it, whether a
# backward reads it, the last node that reads its storage, and its FATE (retained to the step's end, handed back after
# its last reader, recomputed in the backward, or unneeded). The passes that are kept off a gradient's way, the memory
# plan, the checkpointing decision and the duplicate pass's lifetime rule read this one record
# (autograd/program_optimize.mojo `step_record` makes it; no pass derives its own).
#
# This file holds DATA and the hand-back of slots, no pass: the fit (autograd/program_runtime.mojo) reads it and reaches
# no graph pass through it.
#
# THE MEMORY PLAN OF A STEP (`StepPlacement`; the proofs: ~/mojolearn-evidence/w1200/proofs.md, parts A to C).
# Before, every forward value and every gradient buffer kept its slot of the tape to the next reset: a step held the SUM
# of its values and gradients. With the plan, a value whose fate is STEP_FREE gives the slot that holds its words back
# once its last reader has run, and the next node's value or gradient buffer takes it. What is handed back, exactly: the
# one slot, among those the value's own node took, whose buffer IS the value's words; never a gradient buffer, never
# scratch, never another node's slot (a view that shares its operand's buffer finds no slot of its own and hands nothing
# back). The node's record of the address is cleared at the same moment (the tape compares addresses when it admits a
# caller's destination: a stale one would refuse the next operation that takes the slot).
#
# It moves no word (where a value lies changes none), so every build takes it: `identical` and `fast` alike.
#
# THE DEFAULT, BY JUDGMENT (Fable, lane w1223, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"; no A/B
# owed): -D MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF=1 ends it (every value and gradient buffer then keeps its slot to the
# reset, as before). THE REASONING, with what the lane read to close the proof and what it changed for it:
#   IT REMOVES STORAGE AND MOVES NO WORD. A step holds the values a backward reads and the gradients of the walk's
#     frontier where it held the sum of all of them (20 -> 11 and 15 -> 10 slots in the check's two chains, by hand).
#     The plan is made once a set of trained parameters; a step it cannot prove (an undeclared operation), and a
#     conditional fit, run as they did.
#   WHAT IT COSTS IS HOST WORDS, NOT LAUNCHES: one hand-back a value that dies (a search of the handful of slots its own
#     operation took, an exchange of two list entries) and one take a gradient buffer where one was taken at record
#     time; no launch, no wait, no copy, no allocation after the first step (`finish` restores the slots' order). Beside
#     one launch or more a node that is nothing a measurement can see, so none is owed.
#   THE PROOF'S TWO OPEN ROWS, READ (~/mojolearn-evidence/w1200/proofs.md part A, "NOT PROVED BY READING"):
#     autograd/tape.mojo `_binary_vjp` binds an operand's buffer only for the kind that reads it (a product: both; a
#     quotient: OPB_ALL has no row; a sum and a difference: none), which is `_vjp_needs` and the row of
#     `op_backward_reads`. autograd/rankn_fold_ops.mojo `_vjp_term` READS what `RankNRules.reads` says, but its launch
#     (rankn_fold.mojo `_binary_vjp`) BOUND the two operands' saved addresses and the output for every kind, a sum's and
#     a difference's too, whose operands this plan hands back: a pointer argument that names storage another value
#     now holds, or a buffer a grown slot gave to the executor to free. No kernel reads it, but a launch does not
#     bind what it does not own: the lane made that launch bind only what its kind reads, as the 2-D form does.
#   EVERY OTHER TAPE USER PAYS NO SCAN FOR IT: `Tape._refuse_overlap` and `_refuse_seed_overlap` asked each scanned
#     node whether it was recorded without a gradient buffer; they ask once a call whether the graph holds any.
from std.sys.compile import is_defined
from autograd.tape import Tape

#: the fit's step hands forward values' storage back (the file's note). The tape's half is the same define
#: (autograd/tape.mojo STEP_LAZY_GRADIENTS): the two are one switch and are flipped together
comptime GRAPH_STEP_PLACEMENT = not is_defined["MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF"]()

#: lane w1200b: a fit's step recomputes rows of its activations in the backward (activation checkpointing: the decision,
#: autograd/program_optimize.mojo `checkpoint_segments`; the rewrite and why the bits are equal,
#: autograd/program_checkpoint.mojo; the checkpoint door's part, a planned segment's shapes are the run's:
#: autograd/nn_ckpt.mojo CKPT_RECOMPUTE_PLANNED).
#: THE MECHANISM IS COMPILED BY DEFAULT, BY JUDGMENT (Fable, lane w1223, 2026-12-31): -D
#: MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF=1 takes it out (Program.fit(recompute_every=) is then refused in words). WHAT IS
#: NOT THE DEFAULT IS ITS USE: recomputing a segment is one more forward of every node in it, an exchange of time for
#: storage that only the caller can want, so a fit checkpoints nothing unless its `recompute_every` asks (0: the count
#: rule; k: the caller's stride). With the pass as a build experiment the public parameter would have named something
#: no released library runs; compiled in and unasked it costs a fit one compare where its description is kept
#: (autograd/program_kept.mojo `keep_training`) and one read of that description at its entry. The bits are the plain
#: step's (nn_ckpt.mojo's proof: a checkpointed segment is the plain graph bit for bit; the pass admits no draw)
comptime GRAPH_STEP_CHECKPOINT = not is_defined["MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF"]()

#: `StepRecord.fate`
comptime STEP_RETAIN = 0     # held to the step's end: an output, a value a backward reads, or one the record cannot prove
comptime STEP_FREE = 1       # its storage is handed back once node `last` has run; nothing reads it after
comptime STEP_RECOMPUTE = 2  # as STEP_FREE, and made again in the backward from `source` (checkpointing: not assigned yet)
comptime STEP_UNNEEDED = 3   # computed for nothing the step reads (no pass assigns it yet)


struct StepRecord(Movable):
    """What a training step does with each value of its forward (the file's note). Lists by value of the description
    (its inputs, then its nodes); `written` continues with the parameters (autograd/program_optimize.mojo `_held_at`).
    Made once per (description, set of trained parameters); host words only."""
    #: an operation may write its words in place, or it is a view of such words (by value, then by parameter)
    var written: List[Bool]
    #: a gradient may flow through it (a superset of what the tape differentiates at any step)
    var flows: List[Bool]
    #: a backward reads its words after the forward: its own operation's, or a reader's on a gradient's way
    var backward_reads: List[Bool]
    #: a later value may BE its words: it is an operand of an operation whose value may share an operand's storage (a
    #: view; autograd/op_declared.mojo OPL_SHARES). Held to the step's end: the view's node would keep the address
    var shared: List[Bool]
    #: the last node that reads its storage in the step; `nodes` for a value that lives to the step's end
    var last: List[Int]
    #: STEP_* (above)
    var fate: List[Int]
    #: for STEP_RECOMPUTE, the retained value the replay starts from; else -1
    var source: List[Int]
    #: THE BACKWARD'S SIDE (lane w1200; read by the gradient buffers' plan, ~/mojolearn-evidence/w1200/next/gradient_slots.md;
    #: nothing carries it out yet). A value a gradient may flow through has a gradient buffer. `gradient_from[v]`: the
    #: LAST-created reader of v (the node count for an output, whose first term is the loss's): the backward walks last
    #: node first, so v's buffer holds nothing before that node's backward runs. v's own backward (node v) is the last
    #: reader of the buffer; after it the buffer is read by nothing, but where v's operand borrowed it (a same-shape
    #: add's operand, a subtraction's left one, a reshape's: autograd/tape.mojo `_borrows`), which only the tape knows at
    #: the step. -1: no gradient flows through v
    var gradient_from: List[Int]
    #: THE KEPT WORD (lane w1200b; track C's experiment, autograd/kept_ops.mojo; carried by autograd/tape.mojo
    #: `keeps_words` to autograd/import_api.mojo `imp_unary`). -1: the value's operation has no such word, or no gradient
    #: flows through it (no word is made). STEP_RETAIN: the forward stores the word and the value's own backward reads
    #: it: the value's backward runs on the graph the forward recorded. STEP_RECOMPUTE is the decision for a value INSIDE
    #: a checkpointed segment: such a value is no value of the step's description (the segment is one node), its first
    #: pass makes no word (that graph is dropped: `Tape.forward_only`) and its recomputed pass makes and reads it. The
    #: build's define says whether any word is kept at all
    var word_kept: List[Int]
    #: A SOLVER'S NODE (lane w1224; autograd/solver_node.mojo, the one statement of what a solver's backward keeps of its
    #: states and makes again; `solver_node_of` is the one place such a node is read). By value: `solver[v]` the row of
    #: the node's function (SOLVER_HOLDS_*; SOLVER_NO_ROW, -1, for every value that is no solver's node); `interior[v]`
    #: the states its backward walks, its steps (-1: the run's count, adaptive steps or a count given as a tensor; 0: it
    #: walks none); `interior_keep[v]` the stride: 1 every state kept, k > 1 every k-th and the k - 1 between made again in
    #: the backward (the SAME retain-or-recompute decision as `fate`, at the size of a solve: `solver_keep`, whose root
    #: rule is `checkpoint_segments`' own count rule), SOLVER_KEEP_NOTHING (0) where no gradient flows through the node
    #: (no adjoint runs and nothing is retained), SOLVER_KEEP_AT_RUN (-1) where the family applies the rule to the count
    #: it knows when it runs. The solver's states are no slots of the tape (they are the solver's own, on the executor):
    #: the placement never hands them back; the record carries the decision and the counts, so that a step's peak is
    #: stated in one place: `SolverNode.states().held()` states of the node beside the retained activations.
    #: (Applied by lane w1223 from ~/mojolearn-evidence/w1224/for_the_merge.txt part A, as written.)
    var solver: List[Int]
    var interior: List[Int]
    var interior_keep: List[Int]
    #: False: the description holds an operation that declares nothing of what it writes or keeps; every value is
    #: STEP_RETAIN and `last` says the step's end
    var provable: Bool
    #: THE UPDATE'S SIDE: by parameter of the description, whether the fit trains it (the update writes it in place every
    #: step, and a gradient flows to it). Read by the chain pass (`_chain_carries`) and by constant folding
    var trained: List[Bool]
    var inputs: Int
    var nodes: Int

    def __init__(out self, inputs: Int, nodes: Int, parameters: Int):
        self.trained = List[Bool](length=parameters, fill=False)
        self.written = List[Bool](length=inputs + nodes + parameters, fill=False)
        self.flows = List[Bool](length=inputs + nodes, fill=False)
        self.backward_reads = List[Bool](length=inputs + nodes, fill=False)
        self.shared = List[Bool](length=inputs + nodes, fill=False)
        self.last = List[Int](length=inputs + nodes, fill=nodes)
        self.fate = List[Int](length=inputs + nodes, fill=STEP_RETAIN)
        self.source = List[Int](length=inputs + nodes, fill=-1)
        self.gradient_from = List[Int](length=inputs + nodes, fill=-1)
        self.word_kept = List[Int](length=inputs + nodes, fill=-1)
        self.solver = List[Int](length=inputs + nodes, fill=-1)
        self.interior = List[Int](length=inputs + nodes, fill=0)
        self.interior_keep = List[Int](length=inputs + nodes, fill=0)
        self.provable = False
        self.inputs = inputs
        self.nodes = nodes


trait StepHandBack:
    # What the training replay's one body (autograd/program_runtime.mojo `_replay_values`) is given to hand storage
    # back with: `StepPlacement`, or `NoHandBack` for every replay that hands nothing back. The body calls these in its
    # placed instance alone (a compile-time Bool), so the other instance holds no call of them.
    def begin(mut self, mut tape: Tape):
        ...

    def ran(mut self, mut tape: Tape, node: Int, before: Int, recorded: Int, index: Int):
        ...

    def skipped(mut self, mut tape: Tape, node: Int):
        ...


@fieldwise_init
struct NoHandBack(StepHandBack):
    """Nothing is handed back: no statement of the replay calls it. (Lane w1218: ONE field, never read, as
    autograd/program_fold.mojo `NoConstants` has: a trait whose methods take `mut self` on a struct with no field was
    the lane's own listed compile risk; a struct with a field under such a trait is every executor's form.)"""
    var none: Int

    def begin(mut self, mut tape: Tape):
        pass

    def ran(mut self, mut tape: Tape, node: Int, before: Int, recorded: Int, index: Int):
        pass

    def skipped(mut self, mut tape: Tape, node: Int):
        pass


struct StepPlacement(Movable, StepHandBack):
    """THE MEMORY PLAN of a training step, carried out (the file's note). `dies` (from a `StepRecord`'s STEP_FREE
    values: autograd/program_optimize.mojo `program_step_placement`) lists, for each node, the NODES whose value's
    storage nothing reads once that node has run.

    One owner a fit (the fit copies the kept plan once: `plan_copy`). A step calls `begin` once its leaves are made, `ran`
    after each node, and `finish` before the tape's next reset (nothing is taken from the tape between `finish` and that
    reset). `finish` puts every slot back where the step found it, so the next step takes the same slots for the same
    values and a repeat step of the same shapes allocates nothing (the argument of `SlotPlacement`,
    autograd/program_inference_metadata.mojo, whose exchange this is; a value owns ONE slot here, so its place is kept
    by node and a hand-back is a few words, not a pass over the slots)."""
    #: node k's: dies[dies_at[k] : dies_at[k + 1]] (node indices); empty: a plan of nothing
    var dies_at: List[Int]
    var dies: List[Int]
    #: by node: its value is handed back at some node
    var mortal: List[Bool]
    #: by node, valid from the node's own `ran`: the position of the slot that holds its value (-1: none of its own,
    #: or handed back), and the tape's nodes the operation recorded: [first, stop)
    var place: List[Int]
    var first: List[Int]
    var stop: List[Int]
    #: per slot in use: the node whose value it holds (-1: a gradient buffer, scratch, a leaf's: kept to the step's end)
    var holds: List[Int]
    #: per slot: the position it had when the step began
    var slot: List[Int]
    var moved: Bool
    #: THE BACKWARD'S HALF (lane w1200b; autograd/tape.mojo STEP_LAZY_GRADIENTS). By node: the tape nodes its operation
    #: records take their gradient buffer when the backward first writes it and hand it back once their own backward
    #: has run, in place of one buffer a node held from the forward to the reset. From the step's record
    #: (autograd/program_optimize.mojo `program_step_placement`): a value a gradient may flow through
    #: (`StepRecord.flows`), that is no output (`gradient_from` names a node: the loss, the update and the caller read
    #: an output's gradient or seed it), of one of the session's own tensor operations. Empty: none
    var lazy: List[Bool]

    def __init__(out self):
        self.dies_at = List[Int]()
        self.dies = List[Int]()
        self.mortal = List[Bool]()
        self.place = List[Int]()
        self.first = List[Int]()
        self.stop = List[Int]()
        self.holds = List[Int]()
        self.slot = List[Int]()
        self.moved = False
        self.lazy = List[Bool]()

    def __init__(out self, var dies_at: List[Int], var dies: List[Int], nodes: Int, var lazy: List[Bool]):
        self.mortal = List[Bool](length=nodes, fill=False)
        for i in range(len(dies)):  # driver-loop: over the plan's values, once a plan
            self.mortal[dies[i]] = True
        self.dies_at = dies_at^
        self.dies = dies^
        self.place = List[Int](length=nodes, fill=-1)
        self.first = List[Int](length=nodes, fill=0)
        self.stop = List[Int](length=nodes, fill=0)
        self.holds = List[Int]()
        self.slot = List[Int]()
        self.moved = False
        self.lazy = lazy^

    @always_inline
    def places(self) -> Bool:
        """Whether any value's storage is handed back before the step's end, or any gradient buffer is the backward's
        to take."""
        return len(self.dies) > 0 or len(self.lazy) > 0

    def plan_copy(self) -> StepPlacement:
        """The same plan with a step's state of its own. Once a fit."""
        return StepPlacement(self.dies_at.copy(), self.dies.copy(), len(self.mortal), self.lazy.copy())

    def begin(mut self, mut tape: Tape):
        """The step's leaves are made (a trained parameter's gradient buffer is a slot): every slot in use so far is
        kept to the step's end. Once a step."""
        # (lane w1218: the tape is asked through its own small methods, autograd/tape.mojo "WHAT A TRAINING STEP'S
        # MEMORY PLAN ASKS OF THE TAPE"; this struct read and wrote the tape's fields. Each inlines to the same access.)
        self.holds.clear()
        for at in range(tape.slots_taken()):  # driver-loop: over the slots of the step's leaves
            self.holds.append(-1)
        self.slot.clear()
        for at in range(tape.slots_made()):  # driver-loop: over the tape's slots
            self.slot.append(at)
        tape.record_lazily(len(self.lazy) > 0 and self.lazy[0])  # (the first node's; `ran` sets each next one's)

    def ran(mut self, mut tape: Tape, node: Int, before: Int, recorded: Int, index: Int):
        """Node `node` of the description ran: when it began the tape's cursor stood at `before` and the tape held
        `recorded` nodes; its value is the tape's node `index`. Its value's slot is looked for among the slots it took (a
        handful), where it will be handed back at all; then the values that die here give theirs back. Once a node of a
        step."""
        while len(self.holds) < tape.slots_taken():  # driver-loop: over the slots this node took
            self.holds.append(-1)
        while len(self.slot) < tape.slots_made():  # driver-loop: over the slots the tape made for this node
            self.slot.append(len(self.slot))
        if self.mortal[node]:
            self.place[node] = -1
            self.first[node] = recorded
            self.stop[node] = tape.nodes_recorded()
            var address = tape.node_value_address(index)
            for spot in range(before, tape.slots_taken()):  # small-loop(the slots one operation took)
                if tape.slot_address(spot) == address:
                    self.place[node] = spot
                    self.holds[spot] = node
                    break
        for i in range(self.dies_at[node], self.dies_at[node + 1]):  # driver-loop: over the values that die at this node
            var gone = self.dies[i]
            var at = self.place[gone]
            if at < 0:
                continue  # (its words are no slot of its own: a view of its operand's, or the caller's storage)
            # No node names the words the next operation takes: the tape's admission of a destination compares it with
            # every recorded value's address (autograd/tape.mojo `_refuse_overlap`). The nodes that may name them are the
            # ones this value's own operation recorded (its value, and a node inside the operation that the value is a
            # view of): no later operation's value shares them, or the record would hold the value to the step's end
            # (`StepRecord.shared`).
            var words = tape.slot_address(at)
            for t in range(self.first[gone], self.stop[gone]):  # small-loop(the tape nodes one operation recorded)
                if tape.node_value_address(t) == words:
                    tape.forget_value(t)
            var last = tape.slots_taken() - 1
            if at != last:
                tape.exchange_slots(at, last)
                self.slot.swap_elements(at, last)
                var mover = self.holds[last]
                self.holds[at] = mover
                if mover >= 0:
                    self.place[mover] = at
                self.moved = True
            _ = self.holds.pop()
            tape.give_back_last_slot()
            self.place[gone] = -1
        # the next node's gradient buffers: the backward's to take, or taken as it records (one store a node; False
        # after the last node, so the loss's nodes and all that follow record as before)
        tape.record_lazily(node + 1 < len(self.lazy) and self.lazy[node + 1])

    def skipped(mut self, mut tape: Tape, node: Int):
        """Node `node` of the description did NOT run in this step (lane w1218; a constant of the fit read from its kept
        words: autograd/program_fold.mojo, the two experiments in one replay). It took no slot and recorded no node, and
        nothing dies at it that this step holds (its operands are parameters and constants the step did not run
        either); but the NEXT node's gradient buffers are still the plan's to say: without this the node after a
        constant recorded with the constant's own flag (False) and kept a buffer the plan had given to the backward."""
        tape.record_lazily(node + 1 < len(self.lazy) and self.lazy[node + 1])

    def finish(mut self, mut tape: Tape):
        """Every slot back at the position it had when the step began. Before the tape's next reset, after the step's
        last allocation; one test where no slot moved."""
        tape.record_lazily(False)
        if not self.moved:
            return
        while len(self.slot) < tape.slots_made():  # driver-loop: over the slots made after the last node
            self.slot.append(len(self.slot))
        for at in range(len(self.slot)):  # driver-loop: over the tape's slots
            while self.slot[at] != at:  # driver-loop: over one cycle of moved slots: each exchange puts one in its place
                var home = self.slot[at]
                tape.exchange_slots(at, home)
                self.slot.swap_elements(at, home)
        self.moved = False
