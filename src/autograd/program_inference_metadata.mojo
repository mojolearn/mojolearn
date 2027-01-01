# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Immutable parameter addressing and private scratch for one session program, and (lane w1130) what the session keeps of
# a program for the program's life: its plans.
#
# LANE w1130, A PLAN IS MADE ONCE. `OpsSession.program_replays` holds one owner a program (`PreparedInferenceReplay`), made
# at the program's first run and dropped by `OpsSession.program_free` and with the session. The owner now keeps, beside the
# fixed-shape run's inventory, the PLAN of the prepared runs (`ProgramPlan`: the description the graph passes left, its
# replay inventory and its placement), one for the program as captured and one for it optimized, each made at the first
# run that asks for it. WHAT INVALIDATES A PLAN: `program_free`, and nothing else. A plan is made from the program's
# description alone; no statement writes an entry of `OpsSession.programs` after `add_program` but `program_free`; the
# passes prove a shape from a parameter's shape or from a node's own words, never from an input's captured shape, so a
# run of other input shapes takes the same plan; and a parameter that was freed or changed shape is refused by each run's
# own test (`parameter_buffers`), which reads the live session. What else a caller can change makes another plan or none:
# the outputs asked for are the program's own (another capture is another program); `optimize` picks one of the two plans;
# a session has one executor and one numeric mode for its life; a parameter's VALUES (load_weights, an optimizer's step)
# are in no plan; and whether its words are integers is read from the live session at each run.
#
# This file holds the DATA only: the passes are autograd/program_optimize.mojo's, which no unit reaches through a Session
# (autograd/ops_api.mojo imports this file), so an edit of a pass rebuilds the program units and no other.
from sequence.ops import FP
from autograd.program import OpsProgram
from autograd.program_replay_metadata import PreparedProgramReplay
from autograd.tape import Tape
from autograd.program_step_record import StepPlacement  # lane w1200: the step's memory plan, kept with its description


struct ProgramOptimization(Movable):
    """The description the graph passes left and what each did (autograd/program_optimize.mojo)."""
    var program: OpsProgram
    var source_nodes: List[Int]
    var pass_names: List[String]
    var before: List[Int]
    var after: List[Int]
    var rewrites: List[Int]
    #: the elements the hoisted maps would have written after their expansions, and the elements they write before them
    var map_elements_before: Int
    var map_elements_after: Int

    def __init__(out self, p: OpsProgram):
        self.program = p.copy()
        self.source_nodes = List[Int]()
        for k in range(p.n_nodes()):  # driver-loop: over immutable source node provenance
            self.source_nodes.append(k)
        self.pass_names = List[String]()
        self.before = List[Int]()
        self.after = List[Int]()
        self.rewrites = List[Int]()
        self.map_elements_before = 0
        self.map_elements_after = 0

    def record(mut self, name: String, before: Int, rewrites: Int):
        self.pass_names.append(name)
        self.before.append(before)
        self.after.append(self.program.n_nodes())
        self.rewrites.append(rewrites)

    def rewritten(self) -> Bool:
        """Whether any pass changed the description (lane w1176): a program no pass fits is run as it was captured."""
        for k in range(len(self.rewrites)):  # small-loop(the passes: a handful)
            if self.rewrites[k] > 0:
                return True
        return False


struct SlotPlacement(Movable):
    """THE MEMORY PLAN of one inference run (lane w1130): which of the scratch tape's storage slots each value takes.

    `dies` (made once a plan from the declared lifetimes, autograd/program_optimize.mojo `program_placement`) lists, for
    each node, the values whose storage nothing reads once that node has run. `ran` hands those values' slots back, so the
    next node takes them: a run holds the program's widest cut, not the sum of its values. Before, a value's slot was the
    next one in creation order and nothing was taken again before the next run.

    WHICH NODE HANDS A VALUE BACK IS THE PLAN'S (lane w1390), and this struct asks nothing of it: `ran` hands back what
    the list names at the node that names it. The value a node's own value fits best is listed at the node before it,
    last, so that it is the slot taken next (autograd/program_extent.mojo `placement_by_extent`: later than the value's
    last reader, never sooner); the operand an elementwise map overwrites is listed before the map
    (autograd/program_optimize.mojo `in_place_operands`, whose note carries the proof).

    HOW, WITHOUT A TEST IN THE TAPE. `Tape._alloc` takes the slot at the tape's cursor. A slot handed back is exchanged
    with the last one in use and the cursor steps down over it, so it is the next one taken; no operation, no trainer and
    no other run of a tape pays anything. A slot taken by a node belongs to that node's value, scratch included.

    THE SAME ON EVERY LIBRARY AND AT EVERY RUN. Which slot is taken depends on the program's nodes and never on a capacity
    or an address, and `finish` puts the slots back in their own order, so the next run takes the same slots for the same
    values: each holds what the largest of its values needed, and a repeat run of the same shapes allocates nothing.
    A grown slot (`Tape._alloc`'s doubling rule) never holds more than the sum of the values it carried, so no program
    reserves more than it did unplaced.

    THE WORDS. Where a value lies changes no word. A slot is handed back only after the launches that read it were
    queued, on the one queue that runs them in order, as a tape's reset hands every slot to the next graph: on NVIDIA,
    AMD and Apple alike, a launch, an upload (from a stage of its own) and a fill of the next value are queued behind
    them on that queue (sequence/exec_device.mojo), and the CPU library runs each before it returns. A slot that grows
    gives its old buffer to `Exec.free`, which keeps it until the queue has drained.

    One owner a plan. A run asks `places` once: where it answers False it calls nothing else of this struct but `finish`
    (one test). Else `begin`, `ran` a node, and `finish` on every way out of the run, before another graph resets the
    tape."""
    #: node k's values: dies[dies_at[k] : dies_at[k + 1]] (value references: an input's, or n_in + a node's); empty: a
    #: placement of nothing
    var dies_at: List[Int]
    var dies: List[Int]
    #: per slot in use: the value it belongs to (-1: the caller's, kept to the run's end)
    var owner: List[Int]
    #: per slot: the position it had when the run began
    var slot: List[Int]
    var moved: Bool

    def __init__(out self):
        self.dies_at = List[Int]()
        self.dies = List[Int]()
        self.owner = List[Int]()
        self.slot = List[Int]()
        self.moved = False

    def __init__(out self, var dies_at: List[Int], var dies: List[Int]):
        self.dies_at = dies_at^
        self.dies = dies^
        self.owner = List[Int]()
        self.slot = List[Int]()
        self.moved = False

    @always_inline
    def places(self) -> Bool:
        """Whether any value's storage is handed back before the run's end (none in a program whose last operation may
        write in place, or whose values are all outputs)."""
        return len(self.dies) > 0

    def begin(mut self, tape: Tape, inputs: List[FP]):
        """The run's inputs are in the tape's first slots (`Tape.reserve`): the ones that hold input k belong to value k,
        any other slot in use so far to the caller. Once a run."""
        self.owner.clear()
        self.slot.clear()
        for at in range(tape._cursor):  # driver-loop: over the slots of the run's inputs
            var value = -1
            for k in range(len(inputs)):  # small-loop(a program's inputs: a handful)
                if Int(tape._buffers[at]) == Int(inputs[k]):
                    value = k
            self.owner.append(value)
        for at in range(len(tape._buffers)):  # driver-loop: over the scratch tape's slots
            self.slot.append(at)

    def begin_first(mut self, tape: Tape, inputs: Int):
        """`begin` where the tape's first `inputs` slots hold the inputs, one each in their order, and no other slot is in
        use (`OpsSession._replay`): no list of their addresses is made."""
        self.owner.clear()
        self.slot.clear()
        for k in range(inputs):  # driver-loop: over the run's inputs
            self.owner.append(k)
        for at in range(len(tape._buffers)):  # driver-loop: over the scratch tape's slots
            self.slot.append(at)

    @always_inline
    def _exchange(mut self, mut tape: Tape, a: Int, b: Int):
        tape._buffers.swap_elements(a, b)
        tape._capacities.swap_elements(a, b)
        self.slot.swap_elements(a, b)

    def ran(mut self, mut tape: Tape, node: Int, value: Int):
        """Node `node` ran and made value `value`: its slots are that value's, and the values that die here give theirs
        back. Once a node of a run that places: two tests where nothing dies, then one pass over the slots in use a dying
        value."""
        while len(self.owner) < tape._cursor:  # driver-loop: over the slots this node took
            self.owner.append(value)
        while len(self.slot) < len(tape._buffers):  # driver-loop: over the slots the tape made for this node
            self.slot.append(len(self.slot))
        for i in range(self.dies_at[node], self.dies_at[node + 1]):  # driver-loop: over the values that die at this node
            var gone = self.dies[i]
            var at = tape._cursor - 1
            while at >= 0:  # driver-loop: over the slots in use, the last first (a slot moved down is never one passed)
                if self.owner[at] == gone:
                    var last = tape._cursor - 1
                    if at != last:
                        self._exchange(tape, at, last)
                        self.owner[at] = self.owner[last]
                        self.moved = True
                    _ = self.owner.pop()
                    tape._cursor = last
                at -= 1

    def finish(mut self, mut tape: Tape):
        """Every slot back at the position it had when the run began (the outputs' addresses do not change: a value is
        read by its address). Once a run, after its outputs were read; nothing is allocated from the tape after it before
        its reset."""
        if not self.moved:
            return
        while len(self.slot) < len(tape._buffers):  # driver-loop: over the slots a refused node made
            self.slot.append(len(self.slot))
        for at in range(len(self.slot)):  # driver-loop: over the scratch tape's slots
            while self.slot[at] != at:  # driver-loop: over one cycle of moved slots: each exchange puts one in its place
                var home = self.slot[at]
                self._exchange(tape, at, home)
        self.moved = False


struct ProgramPlan(Movable):
    """What the runs of a prepared program share, made once (the file's note): the description as the passes left it,
    the replay's inventory of it and its placement."""
    var optimization: ProgramOptimization
    var replay: PreparedProgramReplay
    var placement: SlotPlacement
    #: lane w1390: why the device cannot hold a run of this plan at the program's captured shapes, in words; empty where
    #: it can (autograd/program_kept.mojo `keep_plan` makes it with the plan; a run tests its length, once)
    var refusal: String

    def __init__(out self, var optimization: ProgramOptimization, var replay: PreparedProgramReplay,
                 var placement: SlotPlacement):
        self.optimization = optimization^
        self.replay = replay^
        self.placement = placement^
        self.refusal = String("")


struct RewrittenRun(Movable):
    """A description the graph passes left, with the replay inventory of it (lane w1176): what a run reads in place of the
    program as captured where the passes found something to rewrite. The inputs, the parameters, the outputs' shapes and
    kinds are the captured program's own (the passes keep the header); the nodes and the outputs' references are not."""
    var program: OpsProgram
    var replay: PreparedProgramReplay
    #: by node: the captured program's node it came from (`ProgramOptimization.source_nodes`)
    var source_nodes: List[Int]

    def __init__(out self, optimization: ProgramOptimization):
        var replay = PreparedProgramReplay(optimization.program)
        replay.name_sources(optimization.source_nodes)
        self.program = optimization.program.copy()
        self.replay = replay^
        self.source_nodes = optimization.source_nodes.copy()


struct PreparedInferenceReplay(Movable):
    var replay: PreparedProgramReplay
    var slots: List[Int]
    var generations: List[Int]
    var buffers: List[Int]
    var integer_words: List[Bool]
    var leaves: List[Int]
    var temporaries: List[Int]
    #: lane w1130: the fixed-shape run's placement; it places nothing until autograd/program_kept.mojo `program_place_fixed`
    #: makes it, once
    var placement: SlotPlacement
    var placed: Bool
    #: lane w1130: the prepared runs' plans, none or one each: of the program as captured, and optimized. A run takes its
    #: plan out and gives it back on every way out (`take_plan`, `give_plan`)
    var plain: List[ProgramPlan]
    var optimized: List[ProgramPlan]
    #: how many plans were made for this program (Program.profile's "plans_built"): one for each form that ever ran
    var plans_built: Int
    #: lane w1176, THE DEFAULT RUN'S DESCRIPTION: none (the fixed-shape run executes the program as captured: no operation
    #: of it repeats another), or one, made once with the placement (autograd/program_kept.mojo `program_place_fixed`):
    #: the program without its repeated operations, or, with the experiment's define, as every graph pass leaves it
    var fixed: List[RewrittenRun]
    #: lane w1176, THE TRAINING STEP'S DESCRIPTION: none, or the one made for the last set of trained parameters
    #: (`trained_for`: one Bool a parameter of the program), with the passes kept away from every value a gradient may
    #: flow through. `trained_made`: whether a description was looked for with `trained_for` (it may have found nothing
    #: to rewrite: then `trained` is empty and the fit runs the program as captured)
    var trained: List[RewrittenRun]
    var trained_for: List[Bool]
    var trained_made: Bool
    #: lane w1223: the stride the fit asked its activations to be recomputed with when `trained` was made
    #: (Program.fit(recompute_every=): -1 not asked, 0 the count rule, k the caller's stride): a part of the kept
    #: description's key beside `trained_for` (autograd/program_kept.mojo `keep_training`)
    var trained_stride: Int
    #: lane w1200, THE STEP'S MEMORY PLAN: none, or the one made with `trained` for the same set of trained parameters
    #: (autograd/program_kept.mojo `keep_training`, with -D MOJOLEARN_GRAPH_STEP_PLACEMENT alone), of the description
    #: the step replays (`trained[0]`'s, or the program as captured). A fit copies it once; it goes with `trained_for`
    var step_plan: List[StepPlacement]
    #: lane w1200b: THE FIT'S CONSTANTS (autograd/program_fold.mojo; with -D MOJOLEARN_GRAPH_CONSTANT_FOLD): by node of
    #: the description the step replays, FOLD_RUN / FOLD_KEPT / FOLD_INSIDE for a fit of `trained_for` WITHOUT a
    #: schedule (autograd/program_optimize.mojo `fold_nodes`); empty: none is constant. A fit copies it once; a fit with
    #: a schedule folds nothing. It goes with `trained_for`
    var step_fold: List[Int]
    #: lane w1252: whether a replay may read its inputs where a lender keeps them (autograd/program_slots.mojo
    #: `slots_lend`): 0 not asked yet, 1 yes, 2 no (an operation of the program may write an operand in place). Asked
    #: once a program, by a replay on lent slots alone
    var lends: Int
    #: lane w1390, THE REFUSAL BEFORE THE FIRST LAUNCH: why the device cannot hold the fixed-shape run (`refusal`, made
    #: with `placement`: autograd/program_kept.mojo `program_place_fixed`) or a step of the fit of `trained_for` at the
    #: captured shapes (`step_refusal`, made with `step_plan`: `keep_training`), in words; empty where it can, where a
    #: shape is unknown, in the CPU library and on an Apple GPU. A run and a fit test the length, once
    var refusal: String
    var step_refusal: String

    def __init__(out self, p: OpsProgram, slot_bits: Int, slot_mask: Int):
        self.replay = PreparedProgramReplay(p)
        var count = len(p.params)
        self.slots = List[Int](capacity=count)
        self.generations = List[Int](capacity=count)
        for h in p.params:  # driver-loop: decode immutable captured handles once, never cache their liveness
            self.slots.append((h & slot_mask) - 1)
            self.generations.append(h >> slot_bits)
        self.buffers = List[Int](capacity=count)
        self.integer_words = List[Bool](capacity=count)
        self.leaves = List[Int](capacity=count)
        self.temporaries = List[Int](capacity=p.n_in + count + p.n_nodes())
        self.placement = SlotPlacement()
        self.placed = False
        self.plain = List[ProgramPlan]()
        self.optimized = List[ProgramPlan]()
        self.plans_built = 0
        self.fixed = List[RewrittenRun]()
        self.trained = List[RewrittenRun]()
        self.trained_for = List[Bool]()
        self.trained_made = False
        self.trained_stride = -1
        self.step_plan = List[StepPlacement]()
        self.step_fold = List[Int]()
        self.lends = 0
        self.refusal = String("")
        self.step_refusal = String("")

    def trained_with(self, trainable: List[Bool]) -> Bool:
        """Whether the training step's description was looked for with exactly this set of trained parameters. One
        compare a parameter, once a fit."""
        if not self.trained_made or len(self.trained_for) != len(trainable):
            return False
        for j in range(len(trainable)):  # driver-loop: over the program's parameters, once a fit
            if self.trained_for[j] != trainable[j]:
                return False
        return True

    def clear_live(mut self):
        # Capacity survives; addresses, flags and tape handles never survive a
        # completed/failed invocation. slots/generations describe the immutable
        # program only; every run must recheck the session's live generation.
        self.buffers.clear()
        self.integer_words.clear()
        self.leaves.clear()
        self.temporaries.clear()
        self.replay.values.clear()
        self.replay.handles.clear()

    def has_plan(self, optimize: Bool) -> Bool:
        return len(self.optimized) > 0 if optimize else len(self.plain) > 0

    def take_plan(mut self, optimize: Bool) raises -> ProgramPlan:
        """The kept plan of the form asked, lent to one run (`has_plan` answered True)."""
        if optimize:
            return self.optimized.pop()
        return self.plain.pop()

    def give_plan(mut self, optimize: Bool, var plan: ProgramPlan):
        """A plan made, or a run's plan given back. A run's handles do not stay in it; its lists' capacity does."""
        plan.replay.values.clear()
        plan.replay.handles.clear()
        if optimize:
            self.optimized.append(plan^)
        else:
            self.plain.append(plan^)
