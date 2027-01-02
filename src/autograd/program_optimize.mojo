# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Opt-in graph metadata passes. No element arithmetic or storage ownership edits.
#
# Lane w1122 (2026-12-30): THE PASSES READ WHAT AN OPERATION DECLARES (autograd/op_declared.mojo: its properties, by
# name), and its recorded argument words. They named operations by bare numbers (6, 13, 14, 33, 34, 71) and asked a
# range test of the codes (autograd/program_tools.mojo `_cse_safe`, deleted); the sets are the same ones, so every
# rewrite is the one it was. No pass depends on the vendor, the hardware or a tensor's size beyond the cost rule each
# states, so every library makes the same rewrite of the same program (AGENTS.md "Where Mojolearn meets other
# frameworks", its last bullet).
#
# Lane w1130 (2026-12-30): `program_plan` makes what the runs of a prepared program share (the passes' description, its
# replay inventory and its placement), ONCE a program: autograd/program_kept.mojo keeps it. `program_placement` is the
# memory plan: when each value's storage is free, from the operations' declared lifetimes. The last-use and use counts
# `ProgramOptimization` carried and nothing read are gone: the placement is their one reader's own.
#
# WHAT EVERY PASS HERE KEEPS (lane w1133's two rules). (1) A random operation's stream is its order among the program's
# random operations: no pass removes, merges, renumbers or reorders one (none declares OPD_REPEATABLE or OPD_WORD_MAP),
# and a pass that ever does must carry the source program's orders into the replay. (2) A gradient is summed over a
# value's readers by their creation order: no pass runs on a graph that is differentiated, and none here changes which
# of a value's readers comes first (the hoist moves maps whose operand has that one reader).
#
# AN IN-PLACE WRITE (lane w1130a). An operation that declares OPL_UNDECLARED may write an operand (an embedding with
# max_norm, a function's INOUT array, a step's state), and a view of the written words, or what they are a view of, reads
# the new ones. Two equal nodes on the two sides of such a write are two values; a value that is written is not the equal
# one that is not; and a view rewritten past the view it read, or an expansion put where a map's own words were, would
# take or miss the write. So no pass touches a value such an operation may write, or a view of one (`_written_values`),
# and duplicate elimination starts anew behind each such operation. A program without one pays the walk that says so.
#
# Lane w1176 (2026-12-30), PHASE 2 (the designs: ~/mojolearn-evidence/w1176/fusion.md and step_graph.md).
# (1) A CHAIN OF ELEMENTWISE STEPS IS ONE NODE (`_fuse_chains`): maps and the four elementwise pairs, each reading the
#     one before it, become operation OPC_CHAIN, one launch (autograd/import_ops.mojo THE CHAIN states why its words are
#     the unfused operations'). The pass reads what an operation declares (autograd/op_declared.mojo `op_chain_step`)
#     and the graph: no shape, no size, no vendor. Whether the one launch serves a run's shapes is decided when the node
#     runs (autograd/chain_api.mojo); where it does not, the node runs its steps, so the plan is right at every shape.
#     THE COST RULE: a chain has at least two steps. One launch for K saves K - 1 launches (what a small tensor pays)
#     and K - 1 stores and loads of every word (what a large one pays), and pays a few integer steps a word a step to
#     read the step's word; fusion.md prices both ends. An experiment, default off: `-D MOJOLEARN_GRAPH_CHAIN_FUSION=1`
#     turns it on (in `identical` builds too: the bits are equal); its A/B is owed.
# (2) THE PASSES RUN ON A TRAINING STEP TOO, ON THE PART NO GRADIENT FLOWS THROUGH (`program_optimize_training`,
#     `_held_values`). Lane w1133's rule 2 is about the readers of a DIFFERENTIATED value; a value no trained parameter
#     reaches has no gradient, so merging, moving or fusing its nodes changes no sum. Every value a gradient may flow
#     through is held: no pass rewrites it, removes it, merges it, moves it or changes who reads it, and the relative
#     creation order of the nodes that stay is kept, so every gradient is the same sum in the same order.
#     Lane w1199: with -D MOJOLEARN_GRAPH_CHAIN_BACKWARD a chain may hold steps on a gradient's way (`_fuse_chains`, THE
#     ORDER OF A GRADIENT'S TERMS): the one exception, with its own proof of the same sums. Rule 1 holds as
#     before: no pass touches a random operation.
# (3) `fast` ALONE (autograd/program_optimize_fast.mojo, a marked fast-only module; each a define, default off):
#     structural merges through differentiated values, and scale factors folded across a rounding. No `identical` build
#     imports that file or compiles a statement of them.
#
# WHICH PASS IS THE DEFAULT, AS THE TRACKS LEFT IT (superseded by LANE w1223's JUDGMENT further down: every pass of
# `_passes` but the chains is the default now). Lane w1176a; the class of each, with its proof: ~/mojolearn-evidence/w1176/passes.tsv. Duplicate
# elimination only REMOVES work, so a program's default run and a fit's step have it (`program_without_repeats`). The
# others EXCHANGE operations for different ones (composed views, a map moved before an expansion, a chain's interpreted
# kernel): they are `optimize=True`'s, and the default's only with a define, until a measurement decides them.
# Lane w1200 read that class through: a merge may not hold a value across operations the captured run did not hold it
# across (`_merge_equal`, THE LIFETIME RULE: without it the pass exchanged work for storage and was no removal). And
# the default is the FIT's alone: a step hands no storage back, so a merged step takes a subsequence of the captured
# step's slots and reserves no more; a placed RUN's reserved bytes are not proved to be no more (a slot keeps its largest
# value's size, and a merge changes which slot a value takes), so the default run's merge is an experiment, default off
# (autograd/program_kept.mojo GRAPH_RUN_DUPLICATES).
#
# Lane w1218 (2026-12-31), THE TWO OPTIMIZER TRACKS READ AS ONE DESIGN (the chain kernels, lane w1199; the planner and the
# step record, lanes w1200 and w1200b). The audit's rows: ~/mojolearn-evidence/w1218/audit.tsv.
#
# ONE STEP RECORD. `step_record(p, trainable)` is the one statement of what a training step does with each value of a
# description; its facts are `_written_values` (written), `_flows` (flows), `op_backward_reads` (backward_reads),
# `_life` (shared), `_last_readers` (last) and the loops in `step_record` itself (gradient_from, word_kept, fate). A
# record is OF ONE DESCRIPTION: a pass that rewrites the description leaves the record of its input behind, so a pass
# never hands its record on; the next reader makes the record of the description it is given. Who reads what:
#   _views, _hoist_word_maps, _duplicates, _fuse_linear, the `fast` passes   written or flows (`_held_values`: the two
#                                                    functions the record is made of; `_held_of` where a record is at hand)
#   _duplicates in a placed step                     last (THE LIFETIME RULE)
#   _fuse_chains with the chain's backward           written, flows, trained (`_chain_carries`); held from the same record
#   checkpoint_segments                              provable, flows, written, gradient_from (the last reader of a value
#                                                    a gradient flows through: the lane's own walk for it is gone)
#   keep_training (program_kept.mojo), ONCE for the description the step replays: `step_placement_of` (fate, last,
#     flows, gradient_from) and `fold_nodes_of` (written, trained)
#   the kept word (word_kept) is carried by the tape (`Tape.forward_only`); asked gradients (asked_gradients.mojo) is the
#     tape's run-time form of flows for vjp / jvp / hvp and is not reached by a fit.
# What stays a pass's own, because it is not a fact of the step: the counts of readers (`_use_counts`: one function
# since this lane; three passes each counted them), the chain pass's `last_reader` (the last reader SO FAR of the scan:
# the order rule is about the nodes already read), and each pass's own decision (which nodes are constant, which
# segments are cut).
#
# THE ORDER OF THE PASSES, and what each owes the one before it. "must": another order is WRONG; "yield": another
# order is right and rewrites less. Rows 1 to 9 are `_passes`; 10 to 12 are autograd/program_kept.mojo `keep_training`
# (a fit's step alone), asserted there once a set of trained parameters.
#   1 _views (reshapes)        first: it reads the captured nodes' own words
#   2 _views (axis orders)     yield: after 1 (a reshape between two permutations is gone)
#   3 _fold_scales (`fast`)    must precede 4: it marks the scales it leaves unread `removable`, which 4 drops
#   3b _fold_numbers           (lane w1453) must precede 4, for the same reason: it writes an operation of constants as
#                              its answer IN PLACE (the node count and every place are kept) and marks the constants it
#                              read `removable`. Yield: after 3 (a `fast` build's folded scale of a constant is then one
#                              constant) and before 6 (equal answers are one node)
#   4 _prune                   must follow 1 to 3 and precede every pass that counts readers: `removable` is by node
#                              of the description 1 to 3 read (the list is indexed by it), and a dead view counted as
#                              a reader would bar 5, 7 and 9, which ask "read by this node alone"
#   5 _hoist_word_maps         yield: before 6 (a merged expansion has two readers and is not hoisted)
#   6 _duplicates              yield: before 7 and 9 (two equal layers or runs are one before they are fused; a fused
#                              node is compared word by word like any other, so after would be right too)
#   7 _fuse_linear             must precede 8: the half-precision marks are written on linear nodes and a mark on a
#                              product that is fused afterwards would be lost. Yield: before 9 (a chain would take the
#                              add and the activation and leave the product alone)
#   8 _half_products (`fast`)  must follow 7 and precede 9: a chain hides a map's code inside its words
#   9 _fuse_chains             must be the last pass of `_passes`: a chain declares nothing (`op_declares` has no row
#                              for OPC_CHAIN), so no pass before it would merge, hoist or fuse across one, and the
#                              nested runner of a checkpointed segment has no chain branch. Kept by `_passes` being
#                              the passes' one caller, with the chain pass its last statement; `_prune` asserts 4
#  10 checkpoint_description   must follow 1 to 9: a segment's nodes are frozen into the node's own words and no pass
#                              reads inside one. A chain node is never inside a segment (it is not OPD_REPEATABLE): a
#                              run of members is cut at a chain
#  11 the step record of the description the step replays, then the memory plan (`step_placement_of`)
#                              must follow every rewrite: the plan is by node of that description. Asserted in the fit,
#                              once a fit: the plan's node count is the description's
#  12 the fit's constants (`fold_nodes_of`), from the same record
#                              must follow every rewrite, as 11. Asserted in the fit: the list's length
# No pass invalidates a record another still reads: 11 and 12 read one record and rewrite nothing.
#
# THE CLASS OF EACH DEFINE (R: default on, a define that ends it; X: an experiment, default off, eligible in an
# `identical` build, its A/B owed; F: `fast` alone, in a marked fast-only module, refused in an `identical` build).
# THE THREE-LINE TEST: (a) does it only REMOVE work, every operation left being a captured one with its own words? then
# R. (b) does it exchange operations, storage or host work for others while every word, every gradient's sum and every
# random stream stays? then X until measured. (c) does it change a word? then F.
#   R  MOJOLEARN_GRAPH_DUPLICATES_OFF (the fit's merge), MOJOLEARN_GRAPH_STEP_DESCRIPTION_OFF,
#      MOJOLEARN_GRAPH_ASKED_GRADIENTS_ONLY_OFF (asked_gradients.mojo)
#   X  (as the two tracks left them; LANE w1223 JUDGED EACH, below) MOJOLEARN_GRAPH_DEFAULT_PASSES,
#      MOJOLEARN_GRAPH_RUN_DUPLICATES, MOJOLEARN_GRAPH_CHAIN_FUSION, MOJOLEARN_GRAPH_CHAIN_BACKWARD,
#      MOJOLEARN_GRAPH_CHAIN_FOLD, MOJOLEARN_GRAPH_CHAIN_PAIRS (the import family's pairs as steps:
#      autograd/op_declared.mojo), MOJOLEARN_MODEL_CHAIN_FUSION (a Sequential's group of elementwise layers:
#      autograd/model.mojo; it runs the chain's kernel and touches no pass here), MOJOLEARN_GRAPH_FUSE_LINEAR,
#      MOJOLEARN_GRAPH_STEP_PLACEMENT, MOJOLEARN_GRAPH_STEP_CHECKPOINT, MOJOLEARN_GRAPH_CONSTANT_FOLD,
#      MOJOLEARN_NEURAL_KEEP_INTERMEDIATE (kept_ops.mojo)
#   F  MOJOLEARN_GRAPH_FAST_TRAIN_MERGE, MOJOLEARN_GRAPH_FAST_SCALE_FOLD, MOJOLEARN_GRAPH_FAST_PRECISION,
#      MOJOLEARN_GRAPH_FAST_FMA_CHAIN
#
# LANE w1223 (FABLE, 2026-12-31), THE JUDGMENT OF EVERY SWITCH (AGENTS.md part 5 "Fable judges the optimizer's switches";
# the record with what would change each: ~/mojolearn-evidence/w1223/judged.tsv; the reasoning stands beside each switch).
# A pass that removes work, or performs the same floating operations in the same order, with its proof read through, is
# THE DEFAULT with a `_OFF` define and no A/B owed. A pass stays off only with the one doubt a machine must decide.
#   DEFAULT ON, `identical` and `fast` (the define that ENDS each):
#     MOJOLEARN_GRAPH_DUPLICATES_OFF, MOJOLEARN_GRAPH_STEP_DESCRIPTION_OFF, MOJOLEARN_GRAPH_ASKED_GRADIENTS_ONLY_OFF,
#     MOJOLEARN_GRAPH_RULE_VALUES_ONCE_OFF (as they were);
#     MOJOLEARN_GRAPH_RUN_DUPLICATES_OFF, MOJOLEARN_GRAPH_DEFAULT_PASSES_OFF (autograd/program_kept.mojo);
#     MOJOLEARN_GRAPH_FUSE_LINEAR_OFF (below); MOJOLEARN_GRAPH_CONSTANT_FOLD_OFF (autograd/program_fold.mojo);
#     MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF and MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF (autograd/program_step_record.mojo:
#     the second is the MECHANISM of Program.fit(recompute_every=); no fit recomputes anything it was not asked to);
#     MOJOLEARN_GRAPH_NUMBER_FOLD_OFF (lane w1453, 2027-01-02: GRAPH_NUMBER_FOLD below, class R of the three-line test).
#   DEFAULT ON IN `fast` ALONE (they change arithmetic and remove work; autograd/program_optimize_fast.mojo):
#     MOJOLEARN_GRAPH_FAST_TRAIN_MERGE_OFF, MOJOLEARN_GRAPH_FAST_SCALE_FOLD_OFF.
#   OFF, each with its doubt and the run that decides it (~/mojolearn-evidence/w1223/needs.txt):
#     MOJOLEARN_GRAPH_CHAIN_FUSION and, each needing it, MOJOLEARN_GRAPH_CHAIN_BACKWARD, _CHAIN_FOLD, _CHAIN_PAIRS,
#     MOJOLEARN_MODEL_CHAIN_FUSION, MOJOLEARN_GRAPH_FAST_FMA_CHAIN: THE APPLE SHADER. Not the bits (the contraction
#     question is closed by reading: GRAPH_CHAIN_FUSION's note) and not the cost (one launch for K at every size): the
#     chain's kernels choose among the three families' formulas by a run-time word inside one loop, four lanes of it
#     in the four-element form, and AGENTS.md part 6 records twice what Apple's compiler does with such a kernel (it
#     looped for ever on the elementwise losses; a kernel past a million inlined instructions took the laptop down).
#     Neither is decided by reading.
#     MOJOLEARN_NEURAL_KEEP_INTERMEDIATE: one more stored word a value against a transcendental an element in the
#     backward: which is cheaper on a device is its memory bandwidth against its arithmetic, a measurement.
#     MOJOLEARN_GRAPH_FAST_PRECISION: bfloat16 operands of a product: `fast` is judged on quality that does not go
#     down, and the error a model's metric takes from half-precision products is not read from the code.
# THE DEFAULT BUILD (no define) therefore runs: in a program's default run and in a fit's step off the gradient's way,
# the view passes, the hoist, the duplicate pass and the linear layer; in a fit's step, the kept description, the
# memory plan, and the fit's constants; and the checkpointing pass where the caller's fit asks for it.
#
# WHICH DEFINES STAND TOGETHER. Every pair of X defines composes, because each pass reads the description (and the
# record of the description) it is GIVEN, never one it remembers:
#   CHAIN_BACKWARD, CHAIN_FOLD, CHAIN_PAIRS without CHAIN_FUSION  REFUSED at compile time (`_passes`): they mean nothing
#   MODEL_CHAIN_FUSION without CHAIN_FUSION                    REFUSED at compile time (autograd/model.mojo
#                                                              `model_predict`): the chain's kernel is not compiled
#   CHAIN_FUSION x FUSE_LINEAR                                 7 before 9: a layer's add and activation are the layer's
#   CHAIN_FUSION x STEP_PLACEMENT                              a chain node is one value with one slot; its gradient
#                                                              buffer is recorded, never the backward's to take
#                                                              (`step_placement_of`); `_flows` knows a chain holds no
#                                                              parameter of its own
#   CHAIN_FUSION x STEP_CHECKPOINT                             a chain node stands outside every segment (row 10)
#   CHAIN_FUSION x CONSTANT_FOLD                               a chain node is never a constant (it declares nothing
#                                                              repeatable): it is run every step. Right; it folds less
#                                                              than the unfused maps would
#   STEP_PLACEMENT x STEP_CHECKPOINT                           the planner's node is OPL_KEEPS (`_life`): its operands
#                                                              and its value are retained; the scratch tape is its own
#   STEP_PLACEMENT x CONSTANT_FOLD                             one replay instance; a node the fold does not run tells
#                                                              the plan so (`StepHandBack.skipped`)
#   STEP_CHECKPOINT x CONSTANT_FOLD                            a constant is off every gradient's way and a segment's
#                                                              members are on one: no node is both
#   KEEP_INTERMEDIATE x STEP_CHECKPOINT (or a user's checkpoint) a segment's first pass keeps no word (`forward_only`)
#   FUSE_LINEAR x the three step defines                       a fused layer is off every gradient's way: one node
#   DEFAULT_PASSES / RUN_DUPLICATES / the R defines x any      they choose WHICH description a run reads, nothing else
# The `fast` defines: each refused in an `identical` build (`_passes`, autograd/chain_api.mojo `chain_launch`).
#
# LANE w1251 (FABLE, 2026-12-31), WHAT THE THIRD READING CHANGED (the record: ~/mojolearn-evidence/w1251/judged.tsv; the
# reasoning stands beside each switch; where a line above says otherwise, this one is the current one).
#   THE CHAINS ARE THE DEFAULT: GRAPH_CHAIN_FUSION, GRAPH_CHAIN_BACKWARD, GRAPH_CHAIN_FOLD (below), the import pairs
#     (autograd/op_declared.mojo CHAIN_IMPORT_PAIRS), each ended by its `_OFF` define, and in `fast` the fused
#     multiply-add (autograd/chain_ops_fast.mojo). The Apple doubt is the KERNELS' own, per target
#     (autograd/chain_rule.mojo CHAIN_KERNEL): a build that holds none runs every chain's recorded steps, the same
#     words. A Sequential's group (MOJOLEARN_MODEL_CHAIN_FUSION) stays off, for Care, not for Apple (autograd/model.mojo).
#     So "WHICH DEFINES STAND TOGETHER" above holds for the default build: every pair named there is on together, and
#     the three compile-time refusals of a follow-on without the chain are gone (the chain's `_OFF` ends them with it).
#   A CALL OF A PUBLIC FUNCTION (GRAPH_FUNCTION_STEP below; autograd/program_calls.mojo GRAPH_FUNCTION_REPEATS): a step
#     that holds calls is planned; a call is on a gradient's way only where an operand is; a call's value is handed
#     back after its last reader (OPL_LENDS); two equal calls of a pure function are one, by THE STAMP the front gives
#     of each function (autograd/op_declared.mojo OPN_*), and a call of the process's state bars the merge behind it.
#   THE ORDER OF THE PASSES is as above; `_duplicates` (row 6) is where the stamps are asked, once a plan.
#
# LANE w1263 (FABLE, 2026-12-31), THE FOURTH READING: every optimizer file read whole, as a compiler reads it.
#   A RECORDED CHAIN'S TAG WAS THE RMS NORM'S (208): autograd/chain_rule.mojo CHAIN_TAG is 212 (its note: with the chain's
#     backward on, every backward through an rms_norm was the chain's).
#   THE STAMP IS OF THE CALL (autograd/program_calls.mojo): a function with an optional out= is as repeatable as its row
#     says where the call leaves it out. LANE w1267: a call given an out= carries "@inplace" or its plan is refused.
#   TWO EQUAL CALLS MADE ONE IS OFF (GRAPH_FUNCTION_MERGE there: the rows' 4,332 declarations were not read body by
#     body, and one false one is a wrong answer; lane w1267 wrote the run and the one line it flips). The barriers and
#     everything GRAPH_FUNCTION_STEP gives stay ON. Every other switch is as lane w1251a's audit left it.
from std.sys.compile import is_defined
from checks.mode_policy import FAST_BUILD
from autograd.program import OpsProgram
from autograd.rankn import RN_MAX_COUNT, RN_MAX_RANK
from autograd.program_inference_metadata import ProgramOptimization, ProgramPlan, SlotPlacement
from autograd.program_replay_metadata import PreparedProgramReplay
from autograd.program_tools import _node_key, _same_node
from autograd.number_fold import numbers_folded  # lane w1453: the fold of an operation of constants (a leaf)
from autograd.op_declared import (
    op_declares, op_is_view, op_lifetime, OPD_REPEATABLE, OPD_SHAPE_WORDS, OPD_EXPANDS, OPD_WORD_MAP, OPC_TRANSPOSE,
    OPC_RESHAPE, OPC_RESHAPE_N, OPC_PERMUTE, OPL_UNDECLARED, OPL_OWN, OPL_SHARES,
)
# lane w1200: `_read_together` reads it (the name was used and not imported)
from autograd.op_declared import OPD_CHAIN_PAIR
# lane w1200: the step record and the memory plan of a training step
from autograd.op_declared import op_backward_reads, OPB_OUTPUT, OPB_ALL, op_kept_word
# lane w1200b: a fit's constants (`fold_nodes`): the words of a node's kind
from autograd.program_fold import FOLD_RUN, FOLD_KEPT, FOLD_INSIDE
# lane w1200b: the codes `_fuse_linear` matches and writes
from autograd.op_declared import OPC_MATMUL, OPC_ADD, OPC_RELU, OPC_SIGMOID, OPC_TANH, OPC_LINEAR
# lane w1200b: the checkpoint decision (`checkpoint_segments`): leaves, no session
from autograd.op_declared import op_result_ints, OPR_FLOATS, OPC_CHECKPOINT, CKPT_WORD_RECOMPUTE, CKPT_PLANNED, OPL_KEEPS
from autograd.program import PROGRAM_PARAM_WEIGHT
# lane w1233: what a function node declares (`_life`)
from autograd.op_declared import op_function_lifetime, OPC_FUNCTION, OPC_FUNCTION_OUTPUT
# lane w1251: a call's lifetime word, and the stamp of a call (`_merge_equal`; made by autograd/program_calls.mojo)
from autograd.op_declared import OPL_LENDS, OPN_REPEATABLE, OPN_WORLD
from autograd.program_calls import GRAPH_FUNCTION_REPEATS, GRAPH_FUNCTION_MERGE, call_stamps
# lane w1233: the two halves of a component of a loop (`fold_constants_program`, `fold_rest_program`)
from autograd.program import PROGRAM_IN_FLOAT
from autograd.rankn import ShapeN
from autograd.program_random import program_node_random
from autograd.program_step_record import StepRecord, StepPlacement, STEP_FREE, STEP_RETAIN, GRAPH_STEP_PLACEMENT
# lane w1224 (its for_the_merge.txt part B, applied by lane w1223): a solver's node is read in ONE place, and the count
# rule of a checkpointed segment and of a solver's kept states is ONE function (a leaf: no import of ours)
from autograd.solver_node import solver_node_of, solver_root, SOLVER_FUNCTION_CODE
# lane w1176: the chain of elementwise steps, and the last code of the session's own tensor operations
from autograd.op_declared import (
    op_chain_step, op_chain_floats, OPC_CHAIN, CHAIN_MAX_STEPS, CHAIN_MAX_FLOAT_STEPS, CHAIN_REG, CHAIN_NONE,
    CHAIN_STEP_NONE, OPD_TENSOR_LAST, CHAIN_THROUGH, op_chain_fold,
)

#: lane w1176: chains of elementwise steps become one node (`_fuse_chains`; the file's note, (1)). AN EXPERIMENT,
#: DEFAULT OFF until its A/B on the box (AGENTS.md "Experiments"; docs/apple-fast/EXPERIMENTS.md
#: MOJOLEARN_GRAPH_CHAIN_FUSION, "written, A/B owed"). The fused launch is proved to write the unfused operations' words
#: (autograd/import_ops.mojo THE CHAIN), which makes the pass ELIGIBLE to be the `identical` default (an `identical`
#: build takes the define); the measurement makes it one. Without the define the passes are the five of phase 1.
#: THE RESIDUE OF THAT PROOF (lane w1218's audit; ~/mojolearn-evidence/w1199/proofs.md section 0). "No compiler fuses a
#: multiply of one step with the add of the next" is a READING of LLVM's and ptxas's rewrites (every product at a step's
#: edge is the pinned product; between two steps stands the flush, a select of two non-constant arms), not a machine
#: result: a closed compiler is not proved. It holds for the chain's forward, its backward (autograd/chain_ops.mojo) and
#: a chain into a reduction alike, so it stands beside this define and the two below.
#: LANE w1223's JUDGMENT (Fable, 2026-12-31): OFF, FOR ONE DOUBT, AND IT IS NOT THAT ONE.
#: (1) THE CONTRACTION RESIDUE IS CLOSED BY READING. What the chain relies on, a pinned and flushed product as the
#:     direct operand of the next add with nothing stored between, is what the `identical` kernels that ship already
#:     rely on INSIDE one body: checks/numerics.mojo `identical_hardsigmoid` is ftz(_act_mul(a, x) + b), and
#:     `identical_hardswish`, `identical_elu` and the fold bodies have the same shape. If a compiler contracted that
#:     pair, those kernels would differ between vendors today and the release's contraction census would say so. The
#:     chain adds no new kind of adjacency, so it needs no run of its own for this.
#: (2) THE COST IS NOT IN DOUBT ON A DEVICE: one launch for K, and K - 1 stores and loads of every word fewer, at
#:     every size (~/mojolearn-evidence/w1176/fusion.md section 4); on the host column the K - 1 thread dispatches
#:     saved stand against a step word read an element, and the host is never raced.
#: (3) THE DOUBT: APPLE'S SHADER COMPILER. `chain_value` (autograd/import_ops.mojo) chooses among `_unary` (7
#:     formulas), `imp_unary_value` (31) and `_bin_value` (4, at two sites) by a run-time word, inside a loop, and the
#:     four-element form holds four lanes of it; AGENTS.md part 6 records that Apple's compiler looped for ever on a
#:     kernel that chose among many float formulas by a run-time code, and that a kernel past a million inlined
#:     instructions is not linked. Whether OP_IMP_CHAIN_FWD is under that budget and starts is a count and a build, not
#:     a reading. THE RUN THAT DECIDES IT (~/mojolearn-evidence/w1223/needs.txt, line 1): tools/ops/metal_isolate.py over
#:     the chain's kernels built with the define (`inlined=` under a million each), then autograd_chain_fusion on the
#:     Apple GPU (the kernel starts and holds every word). When it passes, this line becomes
#:     `not is_defined["MOJOLEARN_GRAPH_CHAIN_FUSION_OFF"]()` and nothing else is owed for it; when it does not, the
#:     remedy is ~/mojolearn-evidence/w1176/next/chain_per_family.md (the family a compile-time parameter).
#: LANE w1251's JUDGMENT (Fable, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"): ON, AND THE DOUBT IS
#: NOW THE KERNEL'S, PER TARGET, NOT THE PASS'S. The second judge (lane w1233) found that the doubt above is Apple's
#: alone and that a chain node has two routes that store the same words: the one launch, and its recorded steps run one
#: by one (autograd/ops_api.mojo `OpsSession._chain`); it did not turn the pass on because the kernels had never been
#: built on any target, and a kernel a compiler refuses would fail the default build. This lane wrote the form that
#: takes that out of the pass's way: WHETHER A BUILD HOLDS THE KERNELS IS ONE COMPILE-TIME WORD OF THE TARGET
#: (autograd/chain_rule.mojo CHAIN_KERNEL: every target but an Apple GPU build's by default; -D
#: MOJOLEARN_GRAPH_CHAIN_KERNEL_OFF=1 leaves them out of any target without an edit), and a build without them runs every
#: chain's steps. THE PASS IS THE SAME ON EVERY LIBRARY (the planner's rewrite never depends on the vendor), so this
#: switch knows nothing of the target: -D MOJOLEARN_GRAPH_CHAIN_FUSION_OFF=1 ends the pass everywhere.
#:   WHAT A BUILD WITH THE KERNELS GAINS: one launch for K, K - 1 stores and loads of every word fewer, at every size
#:     (points (1) and (2) above, both read by two judges).
#:   WHAT A BUILD WITHOUT THEM PAYS (an Apple GPU build, until its run): no launch more or fewer and the same words; a
#:     chain node's steps are run through the session's nested door, which builds three short lists a step a run where
#:     the unfused replay read the node's prepared lists: host words beside a launch each. That is the price of one
#:     plan on every vendor, and it ends when the Apple run passes.
#:   WHAT THE ONE COMPILE DECIDES: whether each target's compiler takes the kernels (they are in the default build of
#:     the Linux targets for the first time). Refused on a target: that target is built with the kernel's off define and
#:     nothing else changes (~/mojolearn-evidence/w1251/needs.txt, the exact lines).
comptime GRAPH_CHAIN_FUSION = not is_defined["MOJOLEARN_GRAPH_CHAIN_FUSION_OFF"]()

#: lane w1200b: matmul, a bias added and an activation become the one LINEAR node (`_fuse_linear`): the fused launch is
#: read through to store the three operations' words (~/mojolearn-evidence/w1200/proofs.md F).
#: DEFAULT ON BY JUDGMENT (Fable, lane w1223, 2026-12-31; no A/B owed): `-D MOJOLEARN_GRAPH_FUSE_LINEAR_OFF=1` ends it.
#: THE REASONING. Three launches a layer become ONE launch of a kernel the product already runs for every Sequential
#: layer (OP_AGK_GEMM_EPI: the GEMM with its bias and activation in the epilogue; the hand-tuned kernel is selected,
#: not changed); the product's fold is the same rule of (M, N, K) for both codes, the bias is added to the FINISHED
#: sum's word (no fused multiply-add with the last term: `gemm_epi_value`), and the activation is the one body. So it
#: removes two launches, a store and a load of every word twice, at every size, and changes no word. It fires only
#: where the description fixes the input as a matrix and off every gradient's way (`_fuse_linear`, WHAT IS NOT PROVED,
#: AND SO NOT MATCHED): what it does not prove it does not touch. One thing a caller can see: a matched layer whose
#: input's columns disagree with the weight at another shape is refused as "linear: input columns must equal weight
#: rows" where it was "matmul inner dimensions differ" (the same call refused at the same node).
comptime GRAPH_FUSE_LINEAR = not is_defined["MOJOLEARN_GRAPH_FUSE_LINEAR_OFF"]()

#: lane w1233 (2026-12-31; the first capability coverage report read optimizer_declared = 0 of 4,950): THE PLANNER READS
#: WHAT A FUNCTION NODE DECLARES (`_life`; autograd/op_declared.mojo `op_function_lifetime`). Every public function reaches
#: a Program as the one code 310, which declared nothing: a program that held one call gave no storage back before it,
#: every operand of the call counted as written in place, and no pass merged or folded across it.
#: DEFAULT ON BY JUDGMENT (Fable, lane w1233; AGENTS.md "Fable judges the optimizer's switches"; no A/B owed):
#: -D MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF=1 ends it. WHAT THE PLANNER MAY DO WITH IT, and why each:
#:   ON   a call without a written tensor and without an estimator's state is no writer: its operands are not
#:        `written`, the passes rewrite, merge and fold on both sides of it, and an INFERENCE run hands the storage of
#:        the values around it back after their last reader; the call's own operands stay to the run's end (lane
#:        w1233: OPL_KEEPS, the value too; lane w1251: OPL_LENDS, the value to its last reader). It only removes work
#:        and storage: every word is computed by the operation that computed it.
#:   (lane w1233 stopped here: "NOT two equal calls made one; NOT a call's forward value handed back; NOT the memory
#:   plan of a TRAINING step that holds a call". Lane w1251 judged each of the three: below.)
#: WHAT WOULD CHANGE IT: a default run of a program with a function node whose answer differs with the define.
comptime GRAPH_FUNCTION_DECLARED = not is_defined["MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF"]()

#: lane w1251 (FABLE, 2026-12-31), THE PLANNER'S KNOWLEDGE OF A CALL, THE FULLER FORM. A training step that held ONE call
#: of a public function was not planned at all (every value retained, every gradient buffer held from the forward to
#: the reset), and every call counted as on a gradient's way whatever it read: composition with the library turned the
#: training memory plan off and kept every pass off everything behind a call. Each use judged by the rule (AGENTS.md
#: "Fable judges the optimizer's switches"); the proofs: ~/mojolearn-evidence/w1251/calls.md.
#:   ON   A STEP THAT HOLDS CALLS IS PLANNED (`step_record`: a call that declares OPL_LENDS no longer makes the step
#:        unprovable). WHY THE PLAN'S PROOF HOLDS WITH A CALL IN THE STEP, read against the session's recording of one
#:        (autograd/ops_api.mojo `_function_node`, `_function_graph_bound`, `_cbw_run_forward`, `_cbw_apply`):
#:        the forward's half: a call's operands are held to the step's end by its declaration, so nothing it was lent
#:        is handed back, whatever its rule or one more output of it reads later; its derivative's node reads COPIES
#:        the node itself made when it was recorded (the rule's saved tensors: a forward output that is an input is
#:        copied, `_cbw_run_forward`), slots its own node took, which the plan never hands back but as the node's own
#:        value; a call finds no other value by a node's address (only an in-place write does, and a call that may
#:        write is OPL_UNDECLARED: such a step stays unplanned).
#:        the backward's half: a call's own node is never recorded without its gradient buffer (the plan asks that of
#:        the session's own tensor operations alone, `step_placement_of`); an operand of it that WAS takes its buffer
#:        at its first contribution by the walk's own statements for every custom node (autograd/tape.mojo `_backward`:
#:        the destinations of a node of tag >= CUSTOM are the parents' own buffers, taken there, or scratch), which
#:        every layer's rule set already runs through in a planned step; the rule's backward program runs on a tape of
#:        its own (`_cbw_apply`) and writes the destinations it is handed and nothing else.
#:   ON   A CALL IS ON A GRADIENT'S WAY ONLY WHERE AN OPERAND OF IT IS (`_flows`): a call that declares OPL_LENDS holds
#:        no parameter of its own (its tensors are its operands; a state is "@state", undeclared), and the session
#:        records its derivative's node only where an input requires a gradient (`_function_graph`). So a call that
#:        reads the batch alone, and everything behind it, is off every gradient's way: the passes rewrite it, the
#:        memory plan hands it back, a checkpointed segment may stand behind it. A superset of what the tape
#:        differentiates still: `flows` of an operand is.
#:   ON   A CALL'S VALUE IS HANDED BACK AFTER ITS LAST READER (OPL_LENDS, autograd/op_declared.mojo) in a default run
#:        and in a step, WHERE NO GRADIENT FLOWS THROUGH THE CALL. Where one flows the value is held to the step's end
#:        (`op_backward_reads` has no row for a call: everything): whether the rule keeps its answer
#:        (autograd/function_rule_kit.mojo `keep_answer`) is known when the node is BOUND, inside the step, after the
#:        plan was made; asking it there would cost every planned fit a test a node a step, for one tensor a call.
#:        Judged NOT worth that (Care: existing callers pay nothing for a new use).
#:   ON   TWO EQUAL CALLS OF A PURE FUNCTION ARE ONE (autograd/program_calls.mojo GRAPH_FUNCTION_REPEATS: its own
#:        switch and reasoning; the stamp the planner is handed, autograd/op_declared.mojo OPN_*). A draw is never
#:        merged; no pass moves a call or changes the order of two calls.
#: -D MOJOLEARN_GRAPH_FUNCTION_STEP_OFF=1 ends the first two (a step that holds a call is unplanned and every call is on
#: a gradient's way, as lane w1233 left them). WHAT WOULD CHANGE IT: a fit of a program that holds a call whose weights
#: differ with the define (identity.w1251.fit-through-a-call states them by hand).
comptime GRAPH_FUNCTION_STEP = GRAPH_FUNCTION_DECLARED and not is_defined["MOJOLEARN_GRAPH_FUNCTION_STEP_OFF"]()

#: lane w1199 (its for_the_merge.txt part A, applied by lane w1200b): in the description of a TRAINING STEP a chain may
#: hold steps a gradient flows through; the session then records the chain as one node whose backward is one launch an
#: operand (autograd/chain_api.mojo THE BACKWARD). ELIGIBLE in an `identical` build (the proofs:
#: ~/mojolearn-evidence/w1199/proofs.md).
#: DEFAULT ON BY JUDGMENT (Fable, lane w1251, 2026-12-31; no A/B owed): -D MOJOLEARN_GRAPH_CHAIN_BACKWARD_OFF=1 ends it
#: here and in the session (autograd/chain_rule.mojo CHAIN_BACKWARD reads the same define, and states the reasoning: the
#: proof was read through by lane w1223; the one doubt was the kernels' on Apple, which is the kernels' own switch now).
#: THE PLANNER'S HALF IS THE SAME ON EVERY LIBRARY: a chain of a training step is formed wherever the order rule holds,
#: whether or not the build holds the kernels; without them the node runs its steps, each with its own backward, at
#: the place the rule proved harmless.
comptime GRAPH_CHAIN_BACKWARD = GRAPH_CHAIN_FUSION and not is_defined["MOJOLEARN_GRAPH_CHAIN_BACKWARD_OFF"]()

#: lane w1199 (part C): a chain may END in a reduction of its last step (a sum or a mean: autograd/op_declared.mojo
#: `op_chain_fold`); the reduction's own launches then compute the chain's words (autograd/chain_ops.mojo A CHAIN INTO A
#: REDUCTION). ELIGIBLE in an `identical` build (~/mojolearn-evidence/w1199/proofs.md section 6).
#: DEFAULT ON BY JUDGMENT (Fable, lane w1251, 2026-12-31; no A/B owed): -D MOJOLEARN_GRAPH_CHAIN_FOLD_OFF=1 ends it
#: here and in the session (autograd/chain_api.mojo CHAIN_FOLD reads the same define and states the reasoning). Without
#: the kernels the node's steps run, the reduction among them as the operation it was.
comptime GRAPH_CHAIN_FOLD = GRAPH_CHAIN_FUSION and not is_defined["MOJOLEARN_GRAPH_CHAIN_FOLD_OFF"]()
# lane w1453 (Fable, 2027-01-02; lane S13a's task 3): AN OPERATION OF CONSTANTS IS ITS ANSWER (`_fold_numbers`;
# autograd/number_fold.mojo holds the rule and its proof in full). THE DEFAULT IN EVERY BUILD, BY JUDGMENT (AGENTS.md
# "Fable judges the optimizer's switches"; no A/B owed); -D MOJOLEARN_GRAPH_NUMBER_FOLD_OFF=1 ends it. THE REASONING:
#   (1) IT REMOVES WORK ONLY. Each folded node was one launch (an elementwise kernel over its constants, and the fills of
#       the constants nothing else reads) and is one fill. No node is added and none moves.
#   (2) THE WORDS ARE THE RUN'S OWN. What is folded is one IEEE-754 operation of two float32 numbers (add, subtract,
#       multiply, divide, a scale), the choice of one of two numbers that differ (minimum, maximum), or a sign cleared or
#       a negative number made 0 (abs, relu): each has ONE answer, which every vendor's kernel, the host column and the
#       host's own arithmetic write. Nothing whose word is a kernel's own body (exp, log, a power, ...) is folded, nothing
#       that is no number, and no tie of zeros: so `identical` takes the pass, on every column together.
#       (Lane w1463: "the host's own arithmetic" was the IEEE operation of the words as they stand, and a kernel loads and
#       stores through the denormal seam: the two parted at a subnormal. The fold now loads each operand through that
#       seam and answers by the kernels' pinned operations: autograd/number_fold.mojo THE FLUSH.)
#   (3) IT KEEPS OFF what the other structural passes keep off (`_held_values`: a value an operation may write in place,
#       and in a training step a value a gradient may flow through), and a constant it read goes only where nothing
#       else reads it (`_prune`).
# Its native check: src/checks/native_tests/asked_gradients.mojo `_numbers_fold` (the decisions by hand, the number
# beside a word, a tie of zeros, a kept-off value).
comptime GRAPH_NUMBER_FOLD = not is_defined["MOJOLEARN_GRAPH_NUMBER_FOLD_OFF"]()


def _header(p: OpsProgram) -> OpsProgram:
    var q = OpsProgram()
    q.live = p.live
    q.n_in = p.n_in
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    q.params = p.params.copy()
    q.param_shapes = p.param_shapes.copy()
    q.param_kinds = p.param_kinds.copy()
    q.out_shapes = p.out_shapes.copy()
    q.out_ids = p.out_ids.copy()
    return q^


def _args(p: OpsProgram, k: Int) -> List[Int]:
    var out = List[Int]()
    for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over node reference metadata
        out.append(p.args[i])
    return out^


def _ints(p: OpsProgram, k: Int) -> List[Int]:
    var out = List[Int]()
    for i in range(p.i_at[k], p.i_at[k + 1]):  # driver-loop: over node integer metadata
        out.append(p.ints[i])
    return out^


def _append(p: OpsProgram, k: Int, mut q: OpsProgram, code: Int,
            args: List[Int], ints: List[Int]):
    q.code.append(code)
    for i in range(len(args)):  # driver-loop: over node reference metadata
        q.args.append(args[i])
    for i in range(len(ints)):  # driver-loop: over node integer metadata
        q.ints.append(ints[i])
    for i in range(p.f_at[k], p.f_at[k + 1]):  # driver-loop: over unchanged float attributes
        q.fs.append(p.fs[i])
    q.end_node()


def _life(p: OpsProgram, k: Int) -> Int:
    """What node k declares of its operands' storage (autograd/op_declared.mojo `op_lifetime`, OPL_*).

    Lane w1200b: a checkpoint node THE PLANNER made (autograd/program_checkpoint.mojo; its recompute word says so) is
    fully known where a user's is not (a user's segment may hold any operation the door admits): its segment holds
    OPL_OWN tensor operations alone, it writes no operand, and its backward reads its operands again (the recompute):
    OPL_KEEPS. So a step that holds one is still provable, and the memory plan works around it."""
    if (p.code[k] == OPC_CHECKPOINT and p.i_at[k + 1] - p.i_at[k] > CKPT_WORD_RECOMPUTE
            and p.ints[p.i_at[k] + CKPT_WORD_RECOMPUTE] == CKPT_PLANNED):
        return OPL_KEEPS
    # Lane w1233, A FUNCTION NODE (code 310: every public function, class and method; 311: one more output of its call).
    # The code says nothing of the call, so the node's own words do (autograd/op_declared.mojo `op_function_lifetime`,
    # the one statement, which the catalog's reader reports from too): a call that marks no tensor "@inplace" and takes
    # no estimator's "@state" writes no operand and holds its operands to the run's end (lane w1251: OPL_LENDS; its
    # value is storage of its own). One more output of a call writes nothing, holds the call's tensor it reads (the
    # call's record is found by it) and answers storage of its own. Read once a node of a plan, never in a run.
    comptime if GRAPH_FUNCTION_DECLARED:
        if p.code[k] == OPC_FUNCTION:
            return op_function_lifetime(p.ints, p.i_at[k], p.i_at[k + 1])
        if p.code[k] == OPC_FUNCTION_OUTPUT:
            return OPL_LENDS
    var first = p.ints[p.i_at[k]] if p.i_at[k + 1] > p.i_at[k] else 0
    return op_lifetime(p.code[k], p.a_at[k + 1] - p.a_at[k], p.f_at[k + 1] - p.f_at[k], first)


def _held_at(p: OpsProgram, reference: Int) -> Int:
    """A reference's place in a list of the program's values followed by its parameters."""
    return reference if reference >= 0 else p.n_values() - reference - 1


def _written_values(p: OpsProgram) -> List[Bool]:
    """By value, then by parameter (`_held_at`): whether an operation of the program may write its words in place, or it
    is a view of such words, or such words are a view of its own. Two walks over the nodes, once a pass."""
    var written = List[Bool](length=p.n_values() + len(p.params), fill=False)
    var k = p.n_nodes() - 1
    while k >= 0:  # driver-loop: over the operations, last to first: from what is written to what it is a view of
        if (_life(p, k) == OPL_UNDECLARED
                or (written[p.n_in + k] and op_is_view(p.code[k], p.a_at[k + 1] - p.a_at[k]))):
            for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
                written[_held_at(p, p.args[i])] = True
        k -= 1
    for node in range(p.n_nodes()):  # driver-loop: over the operations, first to last: from written words to their views
        var operands = p.a_at[node + 1] - p.a_at[node]
        if operands > 0 and op_is_view(p.code[node], operands) and written[_held_at(p, p.args[p.a_at[node]])]:
            written[p.n_in + node] = True
    return written^


def _through_gradients() -> Bool:
    """Whether the structural passes (views, duplicates) also rewrite values a gradient flows through: a `fast`
    relaxation behind its own define (autograd/program_optimize_fast.mojo GRAPH_FAST_TRAIN_MERGE), False in every
    `identical` build, which does not read that file."""
    comptime if FAST_BUILD:
        from autograd.program_optimize_fast import GRAPH_FAST_TRAIN_MERGE
        return GRAPH_FAST_TRAIN_MERGE
    return False


def _held_values(p: OpsProgram, trainable: List[Bool], through: Bool) -> List[Bool]:
    """By value, then by parameter (`_held_at`): the values no pass may rewrite, remove, merge, move or give another
    reader. `_written_values`'s; and, in the description of a TRAINING STEP (`trainable`: one Bool a parameter of the
    program; empty for an inference run), every value a gradient may flow through (lane w1176; the file's note, (2)):
    one an operand of which is a trained parameter or such a value, and, because only the session's own tensor
    operations are known to hold no parameter of their own, the value of every other operation (a layer, a scan, a
    function, an estimator: code above OPD_TENSOR_LAST) and all that read it. The set is a superset of what the tape
    will differentiate at any step (a fit that picks a branch trains a subset of `trainable`). `through` (a `fast`
    relaxation: `_through_gradients`) leaves the second set out. Two more walks over the nodes, once a pass of a plan."""
    var held = _written_values(p)
    if len(trainable) == 0 or through:
        return held^
    var flows = _flows(p, trainable)  # (lane w1200: the step record's `flows`: one statement of it)
    for v in range(p.n_values()):  # driver-loop: over the program's values
        if flows[v]:
            held[v] = True
    return held^


def _flows(p: OpsProgram, trainable: List[Bool]) -> List[Bool]:
    """By value of `p`: whether a gradient may flow through it in a step that trains `trainable` (one Bool a parameter):
    an operand of its operation is a trained parameter or such a value, or the operation is not one of the session's own
    tensor operations (`_held_values`' note). `StepRecord.flows`. One walk over the nodes."""
    var flows = List[Bool](length=p.n_values(), fill=False)
    for node in range(p.n_nodes()):  # driver-loop: over the operations, first to last: a gradient's way back, forward
        # (lane w1218: a chain is the planner's own node over the session's own elementwise operations and holds no
        # parameter of its own: a gradient flows through it exactly where one flows to an operand of it. Without this
        # every chain of a step's final description counted as differentiated and the memory plan freed nothing behind
        # one. No captured program holds the code: a build that forms no chain asks one compare more a node of a plan.)
        var reached = p.code[node] > OPD_TENSOR_LAST and p.code[node] != OPC_CHAIN
        comptime if GRAPH_FUNCTION_STEP:
            # lane w1251 (GRAPH_FUNCTION_STEP's note): a call that writes nothing and takes no state holds no parameter of
            # its own either: its tensors are its operands, and the session records its derivative's node only where one
            # of them requires a gradient. A gradient flows through it exactly where one flows to an operand of it. Two
            # compares a node of a plan for every other operation above the tensor operations
            if ((p.code[node] == OPC_FUNCTION or p.code[node] == OPC_FUNCTION_OUTPUT)
                    and _life(p, node) == OPL_LENDS):
                reached = False
        for i in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            if r >= 0:
                reached = reached or flows[r]
            elif -r - 1 < len(trainable):
                reached = reached or trainable[-r - 1]
        flows[p.n_in + node] = reached
    return flows^


def _held_of(record: StepRecord) -> List[Bool]:
    """`_held_values` of the training step `record` describes, READ FROM THE RECORD (lane w1218): by value, then by
    parameter, written in place or on a gradient's way. For a pass that has the record at hand: it derives neither again."""
    var held = record.written.copy()
    for v in range(len(record.flows)):  # driver-loop: over the description's values
        if record.flows[v]:
            held[v] = True
    return held^


def _use_counts(p: OpsProgram, output_weight: Int) -> List[Int]:
    """By value of `p`: how many operand references name it, an output counted `output_weight` times (1: an output is a
    reader like any other; 2: an output is never "read once"). ONE statement of it since lane w1218 (the hoist, the linear
    fusion and the chain pass each walked the references for it). One walk, once a pass of a plan."""
    var uses = List[Int](length=p.n_values(), fill=0)
    for i in range(len(p.args)):  # driver-loop: over captured graph references
        if p.args[i] >= 0:
            uses[p.args[i]] += 1
    for i in range(len(p.outs)):  # driver-loop: over externally consumed graph values
        if p.outs[i] >= 0:
            uses[p.outs[i]] += output_weight
    return uses^


def step_record(p: OpsProgram, trainable: List[Bool]) -> StepRecord:
    """THE STEP RECORD of a fit of `p` that trains `trainable` (autograd/program_step_record.mojo; the design:
    ~/mojolearn-evidence/w1200/step_record.md): for each value of the forward, whether a gradient may flow through it,
    whether a backward reads it, the last node that reads its storage, and its fate. Host words over the description;
    made once per (description, set of trained parameters), never in a step.

    WHAT IS READ AFTER THE FORWARD. The loss reads the outputs; the update reads gradients and parameters, never a
    forward value; a backward reads, of the forward's values, what `op_backward_reads` names for its operation: so a
    value is read by a backward exactly when its own operation is on a gradient's way and names its own value, or a
    reader on a gradient's way names that operand (a reader no gradient flows through has no backward). `flows` is a
    superset of what the tape differentiates, so `backward_reads` is a superset of what any backward reads.

    WHEN STORAGE IS FREE. `last` is the placement's (`_last_readers`: the last forward reader that keeps nothing, the
    step's end for an output and for what an operation keeps), with every value a backward reads, and every value a
    view may share the words of (`shared`), held to the step's end. A node value with `last` before the end is STEP_FREE.

    WHAT IS LEFT ALONE. A description that holds an operation which declares nothing of what it writes or keeps
    (OPL_UNDECLARED: a state's step, a scan, a custom operation, a function, a composite block) is not provable: such an
    operation may write an operand in place, find a view by a node's address, run a program of its own or keep a value
    that is no operand of it (autograd/tape.mojo `keep_operand`). Every value of such a step is retained."""
    var n = p.n_nodes()
    var record = StepRecord(p.n_in, n, len(p.params))
    record.written = _written_values(p)
    record.flows = _flows(p, trainable)
    for j in range(min(len(trainable), len(p.params))):  # driver-loop: over the program's parameters, once a record
        record.trained[j] = trainable[j]
    # the backward's side: where each gradient buffer is first written (its last-created reader; the loss for an output)
    for k in range(n):  # driver-loop: over the operations, first to last: a later reader overwrites an earlier one
        if not record.flows[p.n_in + k]:
            continue
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            if p.args[i] >= 0 and record.flows[p.args[i]]:
                record.gradient_from[p.args[i]] = k
    for i in range(len(p.outs)):  # driver-loop: over the program's outputs
        if p.outs[i] >= 0 and record.flows[p.outs[i]]:
            record.gradient_from[p.outs[i]] = n
    # the kept word of an activation (`StepRecord.word_kept`): retained where the value's own backward will run
    for k in range(n):  # driver-loop: over the operations, once a record
        var words = p.i_at[k + 1] - p.i_at[k]
        if record.flows[p.n_in + k] and op_kept_word(p.code[k], words, p.ints[p.i_at[k]] if words > 0 else 0):
            record.word_kept[p.n_in + k] = STEP_RETAIN
    # A SOLVER'S NODE (lane w1224): what its backward keeps of the solve's interior and makes again, read from the node's
    # own words by the one reader (autograd/solver_node.mojo `solver_node_of`: the function's row, the step count where
    # it is a recorded word, the caller's checkpoint_every). Off every gradient's way no adjoint runs and nothing is
    # kept. Before `provable`: a function node is undeclared, and its record is filled for a step that is not proved too
    for k in range(n):  # driver-loop: over the operations, once a record
        if p.code[k] != SOLVER_FUNCTION_CODE:
            continue
        var solved = solver_node_of(p.ints, p.i_at[k], p.i_at[k + 1], record.flows[p.n_in + k])
        record.solver[p.n_in + k] = solved.holds
        record.interior[p.n_in + k] = solved.interior
        record.interior_keep[p.n_in + k] = solved.keep
    record.provable = True
    for k in range(n):  # driver-loop: over the operations
        # (lane w1233: a TRAINING step that holds a function node kept every value, whatever the node declares: "no
        # function's derivative rule was read against gradient buffers the backward takes". Lane w1251 read it,
        # GRAPH_FUNCTION_STEP's note: a call that declares OPL_LENDS leaves the step provable. Its operands are held by
        # its lifetime below (`kept`), its value where a gradient flows through it by its row of `op_backward_reads`
        # (none: everything), and its own node is never one the backward takes a buffer for (`step_placement_of`))
        if _life(p, k) == OPL_UNDECLARED:
            record.provable = False
        comptime if not GRAPH_FUNCTION_STEP:
            if p.code[k] == OPC_FUNCTION or p.code[k] == OPC_FUNCTION_OUTPUT:
                record.provable = False
    if not record.provable:
        return record^
    for k in range(n):  # driver-loop: over the operations: what each one's backward reads
        if not record.flows[p.n_in + k]:
            continue
        var reads = op_backward_reads(p.code[k])
        if (reads & OPB_OUTPUT) != 0:
            record.backward_reads[p.n_in + k] = True
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            var j = i - p.a_at[k]
            if r >= 0 and (reads == OPB_ALL or (j < 30 and ((reads >> j) & 1) != 0)):
                record.backward_reads[r] = True
    # what a later value's words may be (a view of it) is held too: the view's node keeps the address of the words, and
    # the tape compares a destination with every recorded address (autograd/program_step_record.mojo `StepPlacement.ran`)
    var kept = record.backward_reads.copy()
    for k in range(n):  # driver-loop: over the operations
        if _life(p, k) == OPL_OWN:
            continue
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            if p.args[i] >= 0:
                record.shared[p.args[i]] = True
                kept[p.args[i]] = True
    record.last = _last_readers(p, kept)
    for v in range(p.n_in, p.n_values()):  # driver-loop: over the node values
        if record.last[v] < n:
            record.fate[v] = STEP_FREE
    return record^


def program_step_placement(p: OpsProgram, trainable: List[Bool]) -> StepPlacement:
    """THE MEMORY PLAN of a step of a fit of `p` that trains `trainable` (autograd/program_step_record.mojo
    `StepPlacement` carries it out): for each node, the nodes whose value is STEP_FREE in the step's record and was read
    last by it. A plan of nothing for a step the record cannot prove. Once per (description, trained set). The record is
    made here; a caller that has the step's record reads `step_placement_of`."""
    var record = step_record(p, trainable)
    return step_placement_of(p, record)


def step_placement_of(p: OpsProgram, record: StepRecord) -> StepPlacement:
    """`program_step_placement` from THE RECORD of the step (lane w1218: autograd/program_kept.mojo `keep_training` makes
    the record of the description a step replays once and hands it to this and to `fold_nodes_of`)."""
    var n = p.n_nodes()
    var dies_at = List[Int](length=n + 1, fill=0)
    for v in range(p.n_in, p.n_values()):  # driver-loop: over the node values
        if record.fate[v] == STEP_FREE:
            dies_at[record.last[v] + 1] += 1
    for node in range(n):  # driver-loop: over the operations: the counts to starts
        var sooner = dies_at[node]
        dies_at[node + 1] += sooner
    var dies = List[Int](length=dies_at[n], fill=0)
    var filled = List[Int](length=n, fill=0)
    for v in range(p.n_in, p.n_values()):  # driver-loop: over the node values
        if record.fate[v] == STEP_FREE:
            var node = record.last[v]
            dies[dies_at[node] + filled[node]] = v - p.n_in
            filled[node] += 1
    # THE BACKWARD'S HALF (lane w1200b; autograd/tape.mojo STEP_LAZY_GRADIENTS): the values whose gradient buffers the
    # backward takes at their first contribution (the backward of node `gradient_from[v]`, the record's) and hands back
    # after their own backward: a gradient may flow through them, they are no output (`gradient_from[v]` is a node, not
    # the loss: the root's seed and what the caller reads stay buffers of the forward), and their operation is one of
    # the session's own tensor operations (the tape's own record paths, read for it: ~/mojolearn-evidence/w1200/proofs.md
    # part E; a layer's or another family's node keeps its buffer, and so does a chain's node, whose recording is track
    # A's and was not read for this). No list where none qualifies.
    var lazy = List[Bool]()
    if record.provable:
        var some = False
        for k in range(n):  # driver-loop: over the operations, once a plan
            var v = p.n_in + k
            var takes = (record.flows[v] and record.gradient_from[v] != n and p.code[k] <= OPD_TENSOR_LAST
                         and p.code[k] != OPC_CHAIN)
            lazy.append(takes)
            some = some or takes
        if not some:
            lazy.clear()
    return StepPlacement(dies_at^, dies^, n, lazy^)


def fold_nodes(p: OpsProgram, trainable: List[Bool], schedule: Int) -> List[Int]:
    """CONSTANT FOLDING INSIDE A FIT, THE DECISION (lane w1200b; item 6; autograd/program_fold.mojo states why a fold
    that lives inside one fit cannot be stale): by node of the step's description `p`, FOLD_RUN, FOLD_KEPT or
    FOLD_INSIDE, for a fit that trains `trainable` (one Bool a parameter) and whose schedule writes parameter
    `schedule` (-1: none). From the description and the operations' declarations alone.

    A NODE IS CONSTANT FOR THE FIT when its operation declares OPD_REPEATABLE (the same operand words give the same
    value words: no draw, no carried state), is OPL_OWN (its value is storage of its own; a view is its operand's
    words and is left to be made each step), is one of the session's own tensor operations, answers float32 words, is
    not written in place, has at least one operand, and EVERY operand is
      - a parameter that the fit does not train (the update writes a trained one every step), that is a weight (not
        declared state, which a step operation writes), that no operation of the program may write in place
        (`_written_values`), and that is not the schedule's (the fit fills it between steps); or
      - an earlier constant node.
    A program input is never constant (it is the batch). Those are the four writers a fit has (proofs.md G).
    FOLD_KEPT: a constant read by a node that is not constant, or an output: its words are kept for the fit.
    FOLD_INSIDE: a constant read by constants alone: after the first step nothing reads it and it is not run.
    STORAGE: a kept constant's words lie in a buffer of the fit where they lay in a slot of the step's tape: the same
    bytes, held for the fit; nothing is kept that a step did not hold."""
    var n = p.n_nodes()
    # (lane w1218: a list shorter than the program's parameters says nothing of the rest: no constant. Every caller hands
    # one Bool a parameter; before, a node that read only the named ones could fold beside unnamed ones.)
    if n == 0 or len(trainable) == 0 or len(trainable) < len(p.params):
        var none = List[Int](length=n, fill=FOLD_RUN)
        return none^
    var record = step_record(p, trainable)
    return fold_nodes_of(p, record, schedule)


def _call_reads_no_input(p: OpsProgram) -> Bool:
    """Whether some call of `p` (code 310) reads no input of the program directly: the one test before the front is
    asked for the calls' stamps (`fold_nodes_of`, A CALL), so that a description whose every call reads the batch asks
    nothing. It states no rule of what is constant (`fold_nodes_stamped` has the one statement of that): a call it lets
    through may still read a trained parameter. From the description alone; one walk, once a fit or a loop's call."""
    for k in range(p.n_nodes()):  # driver-loop: over the operations, once a fit
        if p.code[k] != OPC_FUNCTION:
            continue
        var apart = True
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            if p.args[i] >= 0 and p.args[i] < p.n_in:
                apart = False
        if apart:
            return True
    return False


def _calls_read_as_floats(p: OpsProgram) -> List[Bool]:
    """By node of `p`, for a call (code 310): whether its value and the value of every further output of it (code 311)
    are read ONLY by operations that compute with float32 words (the session's operations 1 to 12: the product of
    matrices, add, subtract, multiply, divide, relu, sigmoid, tanh, exp, log, sqrt, scale) or by a further output of the
    call, and none of them is an output of the program. False for every other node.

    WHY (lane w1376, `fold_nodes_of`, A CALL). A kept constant's words are copied as float32 words and read back as a
    float leaf (autograd/program_runtime.mojo `_replay_values`; a loop's constant is an input declared PROGRAM_IN_FLOAT,
    `fold_rest_program`). A tensor operation says what its value holds (`op_result_ints`); a call's words do not: a
    function may answer whole numbers, a text's handle or an object's state. What the description does say is who READS
    the value, and those twelve operations read float words and nothing else. A value that an output of the program, a
    view, a gather's places, another call or any other operation reads is not proved, and its call runs at every step
    as it did. Host words over the description, two walks, once a fit or a loop's call that holds a call."""
    var n = p.n_nodes()
    var proved = List[Bool](length=p.n_values(), fill=True)
    for k in range(n):  # driver-loop: over the operations: each reader that is none of the twelve
        if (p.code[k] >= 1 and p.code[k] <= 12) or p.code[k] == OPC_FUNCTION_OUTPUT:
            continue
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over the operands of such a reader
            if p.args[i] >= 0:
                proved[p.args[i]] = False
    for i in range(len(p.outs)):  # driver-loop: over the outputs: an answer of the program is read by its caller
        if p.outs[i] >= 0:
            proved[p.outs[i]] = False
    var whole = List[Bool](length=n, fill=False)
    for k in range(n):  # driver-loop: over the operations: a call's own value
        if p.code[k] == OPC_FUNCTION:
            whole[k] = proved[p.n_in + k]
    for k in range(n):  # driver-loop: over the operations: a call's further outputs
        if p.code[k] == OPC_FUNCTION_OUTPUT and p.a_at[k + 1] > p.a_at[k]:
            var r = p.args[p.a_at[k]]
            if r >= p.n_in and not proved[p.n_in + k]:
                whole[r - p.n_in] = False
    return whole^


def fold_nodes_of(p: OpsProgram, record: StepRecord, schedule: Int) -> List[Int]:
    """`fold_nodes` from THE RECORD of the step (lane w1218): which parameters the update writes (`StepRecord.trained`)
    and which values an operation may write in place (`StepRecord.written`) are the record's; this function derives
    neither. `record` is the record of `p` for a list of one Bool a parameter.

    A CALL (lane w1376): the stamps of the description's calls are asked of the front here, under the merge's own word
    (autograd/program_calls.mojo GRAPH_FUNCTION_MERGE: the premise is the same, a row's "repeatable"), and only for a
    description one of whose calls reads no input of the program (`_call_reads_no_input`); `fold_nodes_stamped` decides.
    A build without that word asks nothing and folds no call: the entries are what they were."""
    var stamps = List[Int]()
    comptime if GRAPH_FUNCTION_MERGE:
        if _call_reads_no_input(p):
            stamps = call_stamps(p)
    return fold_nodes_stamped(p, record, schedule, stamps)


def fold_nodes_stamped(p: OpsProgram, record: StepRecord, schedule: Int, stamps: List[Int]) -> List[Int]:
    """THE DECISION of `fold_nodes`, with THE STAMPS of the description's calls given (`stamps`: by node,
    autograd/op_declared.mojo OPN_*; empty: no call is constant, and every entry is what it was before lane w1376).

    A CALL OF A LIBRARY FUNCTION IS CONSTANT FOR THE FIT (lane w1376, 2026-12-31; the pass that did not see across a
    function node: a Cholesky factor, a window, a special function of weights the fit does not train ran at every step)
    when ALL of these hold:
      - its stamp says OPN_REPEATABLE: the function's row declares that two calls on equal operands and words answer
        equal words and do nothing else, it reads no process state, takes no seed, and every mark of the call names
        something the function reads (autograd/program_calls.mojo `call_stamp_of`);
      - no call of the description is stamped OPN_WORLD (a call that sets the process's state may change what a call
        behind it computes: the merge starts anew behind one, and the fold keeps out of such a description whole);
      - it declares OPL_LENDS (`_life`: it writes no operand and takes no state), and its value is not written in place;
      - every operand is constant by the rule of a tensor operation's operands (`fold_nodes`): an untrained weight that
        nothing writes, or an earlier constant. A call of no tensor operand (a window of a length) is constant too;
      - its value, and each further output's, is read as float words alone (`_calls_read_as_floats`).
    A further output of a call (code 311) is constant exactly when its call is.
    WHY THE STEP IS THE SAME. At the fit's first step the call runs as recorded. At a later step its operands hold the
    same words (the four writers of a fit are each excluded, autograd/program_fold.mojo) and its own words are the
    node's, so by its row's declaration it would answer the same words: the kept copy. No gradient is lost: an operand
    that is no trained parameter and no value computed from one requires none, so the session built no rule for the
    node (autograd/function_rules.mojo HOW A RECORDING SESSION USES IT). The same decision on every column: it reads the
    description and the front's flags, nothing of a device.
    WHAT IT COSTS A FIT WITHOUT SUCH A CALL: `with_calls` is False and each node pays one test of it."""
    var n = p.n_nodes()
    var kinds = List[Int](length=n, fill=FOLD_RUN)
    if n == 0:
        return kinds^
    var constant = List[Bool](length=n, fill=False)
    var some = False
    var with_calls = len(stamps) >= n
    var floats = List[Bool]()
    if with_calls:
        for k in range(n):  # driver-loop: over the operations: a call of the process's state keeps every call running
            if (stamps[k] & OPN_WORLD) != 0:
                with_calls = False
    if with_calls:
        floats = _calls_read_as_floats(p)
        for k in range(n):  # driver-loop: over the operations: a further output that is written in place runs at every
            # step, and it reads its call's RESULT: such a call runs too
            if p.code[k] == OPC_FUNCTION_OUTPUT and record.written[p.n_in + k] and p.a_at[k + 1] > p.a_at[k]:
                var call = p.args[p.a_at[k]]
                if call >= p.n_in:
                    floats[call - p.n_in] = False
    for k in range(n):  # driver-loop: over the operations, first to last, once a fit
        var operands = p.a_at[k + 1] - p.a_at[k]
        var words = p.i_at[k + 1] - p.i_at[k]
        var picked = p.ints[p.i_at[k] + 2] if words > 2 else 0
        var ok = (operands > 0 and p.code[k] <= OPD_TENSOR_LAST and (op_declares(p.code[k]) & OPD_REPEATABLE) != 0
                  and _life(p, k) == OPL_OWN and op_result_ints(p.code[k], picked) == OPR_FLOATS
                  and not record.written[p.n_in + k])
        if with_calls:
            if p.code[k] == OPC_FUNCTION:
                ok = ((stamps[k] & OPN_REPEATABLE) != 0 and floats[k] and _life(p, k) == OPL_LENDS
                      and not record.written[p.n_in + k])
            elif p.code[k] == OPC_FUNCTION_OUTPUT:
                # (constant with its call: the operand test below asks whether the call is)
                ok = (operands == 1 and p.args[p.a_at[k]] >= p.n_in
                      and p.code[p.args[p.a_at[k]] - p.n_in] == OPC_FUNCTION and not record.written[p.n_in + k])
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            if r >= 0:
                if r < p.n_in or not constant[r - p.n_in]:
                    ok = False
            else:
                var j = -r - 1
                if (j >= len(record.trained) or record.trained[j] or j == schedule or p.param_kind(j) != PROGRAM_PARAM_WEIGHT
                        or record.written[_held_at(p, r)]):
                    ok = False
        constant[k] = ok
        some = some or ok
    if not some:
        return kinds^
    for k in range(n):  # driver-loop: over the operations: a constant read by constants alone, until a reader says more
        if constant[k]:
            kinds[k] = FOLD_INSIDE
    for k in range(n):  # driver-loop: over the operations: who reads each constant
        if constant[k]:
            continue
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            if r >= p.n_in and constant[r - p.n_in]:
                kinds[r - p.n_in] = FOLD_KEPT
    for i in range(len(p.outs)):  # driver-loop: over the program's outputs
        var r = p.outs[i]
        if r >= p.n_in and constant[r - p.n_in]:
            kinds[r - p.n_in] = FOLD_KEPT
    return kinds^


def fold_constants_program(p: OpsProgram, kinds: List[Int], mut sources: List[Int]) -> OpsProgram:
    """THE CONSTANTS OF `p` AS A PROGRAM OF THEIR OWN (lane w1233; a loop's call: autograd/program_control.mojo
    `_loop_fold`): no input, `p`'s parameters under `p`'s own references, the nodes `kinds` (`fold_nodes`) says are
    constant (FOLD_KEPT and FOLD_INSIDE) in `p`'s order with their own words, and for outputs the FOLD_KEPT ones, in
    node order. A constant's operands are parameters and earlier constants, so every reference is one of this program.
    `sources` (empty at the call) receives the node of `p` each node came from (what a refusal names). Host words over
    the description, once a loop's call."""
    var q = _header(p)
    q.n_in = 0
    q.in_shapes.clear()
    q.in_kinds.clear()
    q.out_shapes.clear()
    q.out_ids.clear()
    var refs = List[Int](length=p.n_values(), fill=-1)
    for k in range(p.n_nodes()):  # driver-loop: over the operations, first to last
        if kinds[k] == FOLD_RUN:
            continue
        var args = _args(p, k)
        for j in range(len(args)):  # driver-loop: over remap graph references
            if args[j] >= 0:
                args[j] = refs[args[j]]
        refs[p.n_in + k] = q.n_values()
        sources.append(k)
        _append(p, k, q, p.code[k], args, _ints(p, k))
    for k in range(p.n_nodes()):  # driver-loop: over the operations: the kept constants are the answers
        if kinds[k] == FOLD_KEPT:
            q.outs.append(refs[p.n_in + k])
            q.out_shapes.append(ShapeN.matrix(1, 1))  # (a placeholder: the run's shape is read where it ran)
    return q^


def fold_rest_program(p: OpsProgram, kinds: List[Int], mut sources: List[Int]) -> OpsProgram:
    """`p` WITHOUT ITS CONSTANTS (lane w1233; `fold_constants_program`'s other half): each FOLD_KEPT node's value is one
    more INPUT, after `p`'s own inputs, in node order (float32 words: a constant answers no other kind, `fold_nodes`);
    the nodes that run at every iteration keep their order among themselves and their words, so every random
    operation keeps its order among the program's random operations and every refusal its place; `p`'s outputs under
    the new references (an output that is a kept constant is that input). A node that runs never reads a FOLD_INSIDE
    constant (that is what the word says). `sources` as `fold_constants_program`'s. Once a loop's call."""
    var q = _header(p)
    var refs = List[Int](length=p.n_values(), fill=-1)
    for i in range(p.n_in):  # driver-loop: over input reference identity
        refs[i] = i
    var extra = 0
    for k in range(p.n_nodes()):  # driver-loop: over the operations: each kept constant is an input
        if kinds[k] == FOLD_KEPT:
            refs[p.n_in + k] = p.n_in + extra
            extra += 1
            q.in_shapes.append(ShapeN.matrix(1, 1))  # (a placeholder, as above)
            q.in_kinds.append(PROGRAM_IN_FLOAT)
    q.n_in = p.n_in + extra
    for k in range(p.n_nodes()):  # driver-loop: over the operations, first to last
        if kinds[k] != FOLD_RUN:
            continue
        var args = _args(p, k)
        for j in range(len(args)):  # driver-loop: over remap graph references
            if args[j] >= 0:
                args[j] = refs[args[j]]
        refs[p.n_in + k] = q.n_values()
        sources.append(k)
        _append(p, k, q, p.code[k], args, _ints(p, k))
    for i in range(len(p.outs)):  # driver-loop: over remap outputs
        var r = p.outs[i]
        q.outs.append(r if r < 0 else refs[r])
    return q^


def _checkpoint_stride(count: Int) -> Int:
    """The least k with k * k >= count: how many nodes a checkpointed segment of a run of `count` holds (`checkpoint_segments`,
    THE COST RULE)."""
    var stride = solver_root(count)  # (lane w1224: the one count rule, a solver's kept states' too: autograd/solver_node.mojo)
    return stride


def checkpoint_segments(p: OpsProgram, trainable: List[Bool], every: Int = 0) -> List[Int]:
    """AUTOMATIC ACTIVATION CHECKPOINTING, THE DECISION (lane w1200b; item 9; the design and what was read for it:
    ~/mojolearn-evidence/w1200/checkpointing.md): the segments of the step of a fit of `p` that trains `trainable` whose
    activations are RECOMPUTED in the backward and not retained: pairs [first node, one past the last], in order, none
    overlapping. From THE STEP RECORD and the operations' declarations alone: no shape, no size, no vendor, so every
    library chooses the same segments of the same program. autograd/program_checkpoint.mojo makes each one the
    session's own checkpoint operation.

    WHICH NODES A SEGMENT MAY HOLD. A node whose value a gradient may flow through (`StepRecord.flows`: a segment off
    every gradient's way has no backward to save storage for), that is no output of the program and that nothing writes
    in place, of an operation that (1) declares OPD_REPEATABLE (the same operand words give the same value words: no
    draw, no carried state: the recompute is then the forward word for word), (2) is OPL_OWN (it keeps nothing and its
    value is storage of its own), (3) is one of the session's own tensor operations (the checkpoint's nested runner
    runs them; it refuses a scan, a custom operation, a block step), (4) answers float32 words (`op_result_ints`
    OPR_FLOATS: a checkpointed segment's output is floating-point, and an operand's kind is then known), and (5) reads
    weights alone among the parameters (a segment may not read declared state). A RUN is a maximal row of consecutive
    such nodes.

    WHERE A SEGMENT ENDS: THE ONE VALUE THAT CROSSES. A segment [f, t) is admitted when every value made inside it but
    its last node's is read by nodes of the segment alone: then one tensor leaves it (the checkpoint node's value IS that
    tensor: no packing, no slices), and what enters it are operands like any operation's. A value made before the segment
    and read inside it is an operand of the node, held as an operation's operand is.

    THE COST RULE (counts of nodes: a description holds no size; exact where the segment's values have one size, a chain
    of equal-width layers, which is the case it is for; no dataset, no benchmark shape). Of a run of S nodes kept every
    k-th value, the step holds S / k boundary values and, while one segment is recomputed, its k values: S / k + k,
    least at k = the least integer with k * k >= S; the price is one more forward of every node in a segment. Below
    S = 9 (k = 3 holds 5 of 9) too little is saved for a second forward: no segment. A segment is cut at the first
    admitted end at or past k nodes; one that would have to run past 2 k nodes to find its end is not made (a segment's
    recompute holds the whole segment: a long one saves nothing), and the search starts again one node later. The last
    segment of a run may be shorter (two nodes at least).

    WHAT IS LEFT ALONE: a step the record cannot prove, and a step that holds ANY random operation (a checkpoint node is
    numbered among a program's random operations, autograd/program_random.mojo, so making one would renumber the others'
    streams and change their draws; with none there is nothing to renumber).

    `every` (lane w1223; Program.fit(recompute_every=), the stride a caller sets as the PDE solvers' and Session.scan's
    `checkpoint_every` set theirs): 0, THE COST RULE above, stride and threshold both. k > 0: the CALLER'S STRIDE: every
    run of at least two members is cut every k nodes by the same cut rule (the first admitted end at or past k nodes, no
    further than 2 k), whatever its length: the caller asked, so the rule's "too little is saved below nine" is not
    asked; a run of k nodes or fewer holds no segment (every value of it is kept, which is what a stride of the run's
    length means), and so k = 1 keeps every value: no segment at all."""
    var segments = List[Int]()
    var n = p.n_nodes()
    var least = 9 if every <= 0 else max(every + 1, 2)  # the shortest run that holds a segment
    if n < least or len(trainable) == 0 or every == 1:
        return segments^
    for k in range(n):  # driver-loop: over the operations, once a plan
        if program_node_random(p.code[k]):
            return segments^
    var record = step_record(p, trainable)
    if not record.provable:
        return segments^
    # THE LAST READER of a value a gradient flows through (n: an output of the program) IS THE RECORD'S `gradient_from`
    # (lane w1218: this function walked the references for it again). Every reader of such a value is itself on the
    # gradient's way (`_flows`: an operand that flows makes its reader flow), so the record's "last-created reader on
    # the way" is the last reader; and it is asked below of such values alone (a member flows).
    ref far = record.gradient_from
    var member = List[Bool](length=n, fill=False)
    for k in range(n):  # driver-loop: over the operations: which may stand in a segment
        var v = p.n_in + k
        var words = p.i_at[k + 1] - p.i_at[k]
        var picked = p.ints[p.i_at[k] + 2] if words > 2 else 0
        var ok = (record.flows[v] and far[v] != n and not record.written[v] and p.code[k] <= OPD_TENSOR_LAST
                  and (op_declares(p.code[k]) & OPD_REPEATABLE) != 0 and _life(p, k) == OPL_OWN
                  and op_result_ints(p.code[k], picked) == OPR_FLOATS)
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            if record.written[_held_at(p, r)]:
                ok = False
            if r < 0 and p.param_kind(-r - 1) != PROGRAM_PARAM_WEIGHT:
                ok = False
        member[k] = ok
    var a = 0
    while a < n:  # driver-loop: over the runs of the description
        if not member[a]:
            a += 1
            continue
        var b = a
        while b < n and member[b]:  # driver-loop: over one run's nodes
            b += 1
        var count = b - a
        if count >= least:
            var stride = _checkpoint_stride(count) if every <= 0 else every
            var f = a
            while b - f >= 2:  # driver-loop: over one run's segments
                # the first admitted end at or past `stride` nodes, no further than twice that: `inner` is the last
                # reader of the values made in [f, t - 1)
                var t = f + 1
                var inner = -1
                var cut = -1
                while t <= b and t - f <= 2 * stride:  # driver-loop: over one segment's candidate ends
                    if (t - f >= stride or t == b) and t - f >= 2 and inner <= t - 1:
                        cut = t
                        break
                    if t < b:
                        inner = max(inner, far[p.n_in + t - 1])
                    t += 1
                if cut < 0:
                    f += 1
                    continue
                segments.append(f)
                segments.append(cut)
                f = cut
        a = b
    return segments^


def _reshape_count(p: OpsProgram, k: Int) -> Int:
    # Only fully explicit positive dimensions. -1, flatten, squeeze and
    # unsqueeze keep their original runtime validation and are not folded.
    if (op_declares(p.code[k]) & OPD_SHAPE_WORDS) == 0:
        return 0
    var at = p.i_at[k]
    var end = p.i_at[k + 1]
    if p.code[k] == OPC_RESHAPE:  # its words: rows, cols
        if end - at != 2:
            return 0
    elif p.code[k] == OPC_RESHAPE_N:  # its words: a mode (0: explicit dims), then the dims
        if end - at < 2 or end - at > 9 or p.ints[at] != 0:
            return 0
        at += 1
    else:
        return 0
    if p.a_at[k + 1] - p.a_at[k] != 1 or p.f_at[k + 1] != p.f_at[k]:
        return 0
    var count = 1
    for i in range(at, end):  # driver-loop: over explicit reshape dimension metadata
        var d = p.ints[i]
        if d <= 0 or count > 0x7fffffffffffffff // d:
            return 0
        count *= d
    return count


def _permutation(p: OpsProgram, k: Int) -> List[Int]:
    # A full explicit permutation carries its own exact-rank validator.
    # Normalize negative axes from its declared rank, never captured sizes.
    var out = List[Int]()
    var at = p.i_at[k]
    var rank = p.i_at[k + 1] - at - 1
    if p.code[k] != OPC_PERMUTE or rank < 1 or rank > 8:
        return out^
    if p.ints[at] != 0 or p.a_at[k + 1] - p.a_at[k] != 1 or p.f_at[k + 1] != p.f_at[k]:
        return out^
    var seen = List[Bool](length=rank, fill=False)
    for i in range(rank):  # driver-loop: over declared permutation rank metadata
        var axis = p.ints[at + 1 + i]
        axis = axis + rank if axis < 0 else axis
        if axis < 0 or axis >= rank or seen[axis]:
            out.clear()
            return out^
        seen[axis] = True
        out.append(axis)
    return out^


def _swap_axes(p: OpsProgram, k: Int) -> List[Int]:
    var out = List[Int]()
    if p.a_at[k + 1] - p.a_at[k] != 1 or p.f_at[k + 1] != p.f_at[k]:
        return out^
    var at = p.i_at[k]
    var n = p.i_at[k + 1] - at
    if p.code[k] == OPC_TRANSPOSE and n == 0:
        out.append(-2)
        out.append(-1)
    elif p.code[k] == OPC_PERMUTE and n == 3 and p.ints[at] == 1:
        # Larger magnitudes are invalid for every supported rank. Preserve
        # the original refusal instead of negating arbitrary signed words.
        if p.ints[at + 1] < -8 or p.ints[at + 1] > 7 or p.ints[at + 2] < -8 or p.ints[at + 2] > 7:
            return out^
        out.append(p.ints[at + 1])
        out.append(p.ints[at + 2])
    return out^


def _swap_permutation(p: OpsProgram, k: Int, rank: Int) -> List[Int]:
    # Only an adjacent explicit permutation proves this exact rank. An
    # isolated swap remains rank-polymorphic and must keep its own validator.
    var axes = _swap_axes(p, k)
    var out = List[Int]()
    if len(axes) != 2 or rank < 2:
        return out^
    var a = axes[0] + rank if axes[0] < 0 else axes[0]
    var b = axes[1] + rank if axes[1] < 0 else axes[1]
    if a < 0 or b < 0 or a >= rank or b >= rank:
        return out^
    for j in range(rank):  # small-loop(rank: at most eight axes): proven permutation metadata
        out.append(b if j == a else (a if j == b else j))
    return out^


def _views(mut plan: ProgramOptimization, mut removable: List[Bool], reshape: Bool, trainable: List[Bool]):
    var p = plan.program.copy()
    var q = _header(p)
    var changed = 0
    # (lane w1176: with the values a gradient may flow through, in a training step's description: a view of one is one)
    var written = _held_values(p, trainable, _through_gradients())
    # lane w1223 (the pass is the default run's now: autograd/program_kept.mojo GRAPH_DEFAULT_PASSES): a reshape reads
    # past the reshape it read only where that one is read by it ALONE and is no output. A reshape of a view may copy
    # (autograd/tape.mojo `_reshape_copies`: no strides over the view's words give the new shape): with another reader
    # the inner reshape stays and makes its copy, and the outer one, reading the view itself, could make a second
    # where it was a free view of the first. Read by the outer one alone, the inner one goes (`_prune`): the same copy
    # or none. One walk of the references, once a plan, for the reshape pass alone.
    var uses = List[Int]()
    if reshape:
        uses = _use_counts(p, 2)
    for k in range(p.n_nodes()):  # driver-loop: over topological graph metadata rewrite
        var args = _args(p, k)
        var ints = _ints(p, k)
        var code = p.code[k]
        if len(args) == 1 and args[0] >= p.n_in and not written[args[0]]:
            var j = args[0] - p.n_in
            if reshape:
                var count = _reshape_count(p, k)
                if count > 0 and count == _reshape_count(q, j) and uses[args[0]] == 1:
                    # Both accept exactly the same element count. Retain the
                    # final reshape and its output shape/count validator.
                    args[0] = q.args[q.a_at[j]]
                    removable[j] = True
                    changed += 1
            else:
                var outer = _permutation(p, k)
                var inner = _permutation(q, j)
                if len(outer) > 0 and len(inner) == 0:
                    inner = _swap_permutation(q, j, len(outer))
                elif len(inner) > 0 and len(outer) == 0:
                    outer = _swap_permutation(p, k, len(inner))
                if len(outer) > 0 and len(outer) == len(inner):
                    code = OPC_PERMUTE
                    ints.clear()
                    ints.append(0)
                    for axis in range(len(outer)):  # driver-loop: over explicit permutation axes
                        ints.append(inner[outer[axis]])
                    args[0] = q.args[q.a_at[j]]
                    removable[j] = True
                    changed += 1
                    # Even an identity keeps this permutation operation:
                    # variable-rank callers must still meet its exact rank.
                else:
                    var a = _swap_axes(p, k)
                    var b = _swap_axes(q, j)
                    if len(a) == 2 and len(b) == 2:
                        if (a[0] == b[0] and a[1] == b[1]) or (a[0] == b[1] and a[1] == b[0]):
                            # An involution becomes an identity swap with the
                            # stricter original axis. _swap still validates
                            # ndim >= 2 and both original axes' minimum rank.
                            var need_a = a[0] + 1 if a[0] >= 0 else -a[0]
                            var need_b = a[1] + 1 if a[1] >= 0 else -a[1]
                            var guard = a[0] if need_a >= need_b else a[1]
                            code = OPC_PERMUTE
                            ints.clear()
                            ints.append(1)
                            ints.append(guard)
                            ints.append(guard)
                            args[0] = q.args[q.a_at[j]]
                            removable[j] = True
                            changed += 1
        _append(p, k, q, code, args, ints)
    q.outs = p.outs.copy()
    plan.program = q^
    plan.record("explicit_reshape_chain" if reshape else "permutation_composition", p.n_nodes(), changed)


def _prune(mut plan: ProgramOptimization, removable: List[Bool]):
    var p = plan.program.copy()
    # THE ORDER, asserted (lane w1218; the file's note, row 4): `removable` is by node of the description the passes
    # before this one read, and none of them may have dropped or added a node
    debug_assert(len(removable) == p.n_nodes(), "the graph passes: a pass before the prune changed the node count")
    var needed = List[Bool](length=p.n_nodes(), fill=False)
    for k in range(p.n_nodes()):  # driver-loop: over preserve original execution/validation roots
        needed[k] = not removable[k]
    for i in range(len(p.outs)):  # driver-loop: over preserve every output, including aliases
        if p.outs[i] >= p.n_in:
            needed[p.outs[i] - p.n_in] = True
    var k = p.n_nodes() - 1
    while k >= 0:  # driver-loop: over reverse reachability through graph references
        if needed[k]:
            for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over predecessor references
                if p.args[i] >= p.n_in:
                    needed[p.args[i] - p.n_in] = True
        k -= 1
    var q = _header(p)
    var refs = List[Int]()
    var origins = List[Int]()
    for i in range(p.n_in):  # driver-loop: over input reference identity
        refs.append(i)
    for i in range(p.n_nodes()):  # driver-loop: over compact proven dead intermediates
        if not needed[i]:
            refs.append(-1)
            continue
        var args = _args(p, i)
        for j in range(len(args)):  # driver-loop: over remap graph references
            if args[j] >= 0:
                args[j] = refs[args[j]]
        refs.append(q.n_values())
        origins.append(plan.source_nodes[i])
        _append(p, i, q, p.code[i], args, _ints(p, i))
    for i in range(len(p.outs)):  # driver-loop: over remap outputs
        var r = p.outs[i]
        q.outs.append(r if r < 0 else refs[r])
    plan.program = q^
    plan.source_nodes = origins^
    plan.record("dead_intermediates", p.n_nodes(), p.n_nodes() - plan.program.n_nodes())


def _beneath(p: OpsProgram, value: Int) -> Int:
    """The value whose words node value `value` may share: its first operand where it declares OPL_SHARES, else none
    (-1; an input's reference and a parameter's end a walk too)."""
    var node = value - p.n_in
    return p.args[p.a_at[node]] if _life(p, node) == OPL_SHARES else -1


def _read_together(p: OpsProgram, refs: List[Int]) -> Int:
    """A node of `p` that may not go, or -1. `refs`: by value, the value that stands for it once the duplicates are merged.
    An operation that read two storages must not read one twice: a loss copies its target when it is the prediction's own
    words (one launch more), cross entropy refuses codes that are its logits (autograd/tape.mojo `loss_terms`,
    `cross_entropy`). The four elementwise pairs (OPD_CHAIN_PAIR) bind one buffer once and make the one launch they made,
    so they may. Two operands meet where one value now stands for two different ones of what each may share the words of
    (the operand itself, and what is beneath it: a view a dense reader copied had words of its own). Answers the later of
    those two values' nodes: it stays a value of its own. Once a plan, over the operand pairs."""
    for k in range(p.n_nodes()):  # driver-loop: over the operations
        if (op_declares(p.code[k]) & OPD_CHAIN_PAIR) != 0:
            continue
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            for j in range(p.a_at[k], i):  # driver-loop: over the operands before it
                var u = p.args[i]
                while u >= p.n_in:  # driver-loop: over what the one operand may share the words of
                    var v = p.args[j]
                    while v >= p.n_in:  # driver-loop: over what the other may
                        if u != v and refs[u] == refs[v]:
                            return max(u, v) - p.n_in
                        v = _beneath(p, v)
                    u = _beneath(p, u)
    return -1


def _duplicates(mut plan: ProgramOptimization, trainable: List[Bool]):
    """Of equal operations the first is computed and stands for the others (`_merge_equal`), but where one operation would
    then read one storage for two (`_read_together`): the later of the two stays, and the merge is made again without
    it. Each turn keeps one more operation, so it ends; a program without such an operation takes one turn."""
    var p = plan.program.copy()
    # (lane w1176: with the values a gradient may flow through, in a training step's description: two equal nodes on a
    # gradient's way stay two, so each value's gradient is summed over the readers it had; equal nodes share their
    # operands, so both are held or neither)
    var written = _held_values(p, trainable, _through_gradients())
    # lane w1200, NO VALUE IS HELD LONGER THAN IT WAS. A run that places its storage (every inference run: `trainable`
    # empty) merges a node into an equal earlier one only while the earlier one's storage is still held (`_merge_equal`,
    # THE LIFETIME RULE); `last` is what tells. A fit's step hands no storage back before its reset: there every value
    # lives to the step's end, a merged one is one value fewer for the whole step, and no test is asked (an empty list).
    var last = List[Int]()
    if len(trainable) == 0:
        last = _last_readers(p, List[Bool]())
    else:
        comptime if GRAPH_STEP_PLACEMENT:
            # (a step that hands storage back: the step record's lifetimes; a step it cannot prove holds every value to
            # its end, and so does a merged one)
            var record = step_record(p, trainable)
            if record.provable:
                last = record.last.copy()
    # lane w1251: THE STAMPS of the description's calls (autograd/program_calls.mojo: what the front says of each
    # function, asked once a plan; empty for a description without a call): two equal calls of a pure function are one
    var calls = call_stamps(p)
    var refs = List[Int]()
    var origins = List[Int]()
    var q = _merge_equal(p, written, plan.source_nodes, last, refs, origins, calls)
    while q.n_nodes() < p.n_nodes():  # driver-loop: over the operations two values of which one operation reads
        var apart = _read_together(p, refs)
        if apart < 0:
            break
        written[p.n_in + apart] = True
        refs.clear()
        origins.clear()
        q = _merge_equal(p, written, plan.source_nodes, last, refs, origins, calls)
    plan.program = q^
    plan.source_nodes = origins^
    plan.record("exact_duplicate_elimination", p.n_nodes(), p.n_nodes() - plan.program.n_nodes())


def _merge_equal(
    p: OpsProgram, written: List[Bool], source_nodes: List[Int], last: List[Int], mut refs: List[Int],
    mut origins: List[Int], calls: List[Int],
) -> OpsProgram:
    """`p` with each node that equals an earlier one gone, its readers given the earlier one's value; a node whose value
    is in `written` stays, and nothing is taken for it. `refs` (empty at the call): by value of `p`, its value here;
    `origins` (empty at the call): by node here, its source.

    A CALL (lane w1251; `calls`: by node of `p`, THE STAMP of each call, autograd/op_declared.mojo OPN_*; empty: none
    was made). Two calls of the same words (the function's path and its arguments' text, byte for byte) on the same
    operands are one where the stamp says OPN_REPEATABLE: the node found is compared word by word as every other, the
    lifetime rule below is asked of it as of every other (a call's value is held to its last reader), and
    `_read_together` keeps apart what one operation would then read twice. A call stamped OPN_WORLD starts the merge
    anew behind it, as an operation that writes in place does. One more output of a call (code 311) is the same
    output of the same call wherever its words and its call are the same: merged as a repeatable operation is. Every
    other call stays as it is and bars nothing: a draw is never one with another.

    THE LIFETIME RULE (lane w1200). `last`: by value of `p`, the last node that reads its storage in a placed run
    (`_last_readers`); empty for a run that hands no storage back before its end. With it, node k is merged into the
    equal kept node only if that node's value, or a value already merged into it, is still held when k would run
    (`until[found] >= k - 1`: held through node k - 1 at least); else k is computed as it was and is the node later equal
    ones are compared with. WHY THAT HOLDS NO STORAGE LONGER (the proof in full: ~/mojolearn-evidence/w1200/proofs.md,
    part D). The merged value is held from its first node to the last reader any of the merged nodes had, and by the
    rule each of those nodes' own lifetimes begins before the ones before it have all ended: at every node of the run
    one of the values it stands for was held in `p`'s run too, and it has their shape. Operands lose readers and gain
    none. So at every node the values the merged run holds are, one for one, values `p`'s run held there. Without the
    rule a value made early, read once, and made again at the program's end would be held across everything between."""
    # Lane w1130: ONE LOOK-UP A NODE. The kept nodes are found by a key of their code, inputs and argument words
    # (`_node_key`), each compared word by word (`_same_node`) before it is taken; every node was compared with every
    # earlier one before (a program of n nodes: n * n / 2 comparisons). The node found is the same one: of the kept
    # repeatable nodes at most one is equal to a given node.
    var q = _header(p)
    var newest = Dict[Int, Int]()  # a key: the last kept node that has it
    var older = List[Int]()  # a kept node: the kept node before it of the same key (-1: none)
    var until = List[Int]()  # a kept node: the last node of `p` that reads it or a value merged into it (THE LIFETIME RULE)
    for k in range(p.n_in):  # driver-loop: over input reference identity
        refs.append(k)
    for k in range(p.n_nodes()):  # driver-loop: over exact deterministic node matching
        var args = _args(p, k)
        for i in range(len(args)):  # driver-loop: over canonical predecessor references
            if args[i] >= 0:
                args[i] = refs[args[i]]
        var found = -1
        var same_key = -1
        var repeatable = (op_declares(p.code[k]) & OPD_REPEATABLE) != 0
        var world = False
        comptime if GRAPH_FUNCTION_REPEATS:
            # lane w1251 (the docstring, A CALL): two compares a node for every operation that is no call
            if p.code[k] == OPC_FUNCTION:
                var stamp = calls[k] if k < len(calls) else 0
                # (lane w1263: the barrier below is the default; the merge of two calls waits for the run that checks
                # the rows' declarations: autograd/program_calls.mojo GRAPH_FUNCTION_MERGE, a compile-time word)
                repeatable = GRAPH_FUNCTION_MERGE and (stamp & OPN_REPEATABLE) != 0
                world = (stamp & OPN_WORLD) != 0
            elif p.code[k] == OPC_FUNCTION_OUTPUT:
                repeatable = True
        if _life(p, k) == OPL_UNDECLARED or world:
            newest.clear()  # (it may write what a node before it read: no node behind it is one of those)
        elif repeatable and not written[p.n_in + k]:
            var key = _node_key(p, k, args)
            same_key = newest.get(key, -1)
            found = same_key
            while found >= 0 and not _same_node(p, k, q, found, args):  # driver-loop: over kept nodes of one key
                found = older[found]
            # (the newest equal kept node is the one held longest: an older one was passed over because it had gone)
            if found >= 0 and len(last) > 0 and until[found] < k - 1:
                found = -1
            if found < 0:
                newest[key] = q.n_nodes()
        if found >= 0:
            refs.append(q.n_in + found)
            if len(last) > 0:
                until[found] = max(until[found], last[p.n_in + k])
        else:
            refs.append(q.n_values())
            origins.append(source_nodes[k])
            older.append(same_key)
            until.append(last[p.n_in + k] if len(last) > 0 else 0)
            _append(p, k, q, p.code[k], args, _ints(p, k))
    for k in range(len(p.outs)):  # driver-loop: over preserve output reference order
        var r = p.outs[k]
        q.outs.append(r if r < 0 else refs[r])
    return q^


def _fixed_shape(p: OpsProgram, value: Int) -> List[Int]:
    # Parameters retain their exact shape at every replay. An explicit
    # positive reshape validates its element count before the candidate runs.
    # Captured input shapes are not proof: run_dynamic can change them.
    var dims = List[Int]()
    if value < 0:
        var index = -value - 1
        if index < len(p.param_shapes):
            var shape = p.param_shapes[index]
            for k in range(shape.ndim):  # driver-loop: over fixed parameter shape metadata
                dims.append(shape.d[k])
    elif value >= p.n_in:
        var node = value - p.n_in
        if _reshape_count(p, node) > 0:
            var start = p.i_at[node] + (1 if p.code[node] == OPC_RESHAPE_N else 0)
            for k in range(start, p.i_at[node + 1]):  # driver-loop: over explicit reshape metadata
                dims.append(p.ints[k])
    return dims^


def _expand_counts(p: OpsProgram, node: Int) -> Tuple[Int, Int]:
    if ((op_declares(p.code[node]) & OPD_EXPANDS) == 0 or p.a_at[node + 1] - p.a_at[node] != 1
            or p.f_at[node + 1] != p.f_at[node]):
        return (0, 0)
    var source = _fixed_shape(p, p.args[p.a_at[node]])
    var target = _ints(p, node)
    if len(source) < 1 or len(source) > RN_MAX_RANK or len(target) < 1 or len(target) > RN_MAX_RANK:
        return (0, 0)
    var before = 1
    var after = 1
    var target_count = 1
    var rank = max(len(source), len(target))
    for axis in range(rank):  # driver-loop: over statically proven broadcast dimensions
        var a = source[axis - rank + len(source)] if axis >= rank - len(source) else 1
        var b = target[axis - rank + len(target)] if axis >= rank - len(target) else 1
        # Match the existing positive/addressable shape contract; never elide
        # a failing broadcast or move arithmetic ahead of its refusal.
        if a < 1 or b < 1 or (a != b and a != 1 and b != 1):
            return (0, 0)
        var size = max(a, b)
        if after > RN_MAX_COUNT // a or before > RN_MAX_COUNT // size or target_count > RN_MAX_COUNT // b:
            return (0, 0)
        after *= a
        before *= size
        target_count *= b
    return (before, after)


def _hoist_word_maps(mut plan: ProgramOptimization, trainable: List[Bool]):
    # GRAPH_BROADCAST_RELU_20261020: opt-in only. Lane w1130: every map that DECLARES OPD_WORD_MAP (relu alone before),
    # and a chain of them.
    # THE PROOF. Such a map m writes, at output word t, F(g(F(x[t]))): F the flush every kernel's load and store apply, g
    # a scalar function of the loaded word and of the node's own argument words. An expansion E copies whole words
    # (imp_expand: `rn_copy_strided` with the words kept), or shares them: E(x)[t] = x[s(t)] for a map s of positions.
    # So m(E(x))[t] = F(g(F(x[s(t)]))) = m(x)[s(t)] = E(m(x))[t]: the same word, signed zeros, NaNs and subnormals
    # included, for whatever g is. No floating arithmetic is reassociated and no reduction is rewritten; each element's
    # arithmetic is the one it was, done once instead of once a copy. An integer operand's words pass the same F either
    # way, and the map's result holds floating-point words either way. Training stays original.
    # Adjacent, single-consumer, non-output expands only. Static shapes prove
    # that the retained expand cannot newly fail after the moved arithmetic.
    var p = plan.program.copy()
    var q = _header(p)
    # (lane w1176: with the values a gradient may flow through, in a training step's description: the last map of a chain
    # is tested below, and a chain of one-operand maps behind an expansion is on a gradient's way whole or not at all)
    var written = _held_values(p, trainable, False)
    var uses = _use_counts(p, 1)
    var origins = List[Int]()
    var changed = 0
    var k = 0
    while k < p.n_nodes():  # driver-loop: over adjacent graph metadata candidates
        # The chain: the maps at k + 1 .. k + maps, each of one operand, the value before it, which nothing else reads.
        # Each keeps its own argument words (a factor, bounds, an approximation).
        var counts = (0, 0)
        var maps = 0
        if (op_declares(p.code[k]) & OPD_EXPANDS) != 0:
            while k + maps + 1 < p.n_nodes() and uses[p.n_in + k + maps] == 1:  # driver-loop: over a chain of maps
                var following = k + maps + 1
                if ((op_declares(p.code[following]) & OPD_WORD_MAP) == 0
                        or p.a_at[following + 1] - p.a_at[following] != 1
                        or p.args[p.a_at[following]] != p.n_in + k + maps):
                    break
                maps += 1
            # (the last map's words are its own; behind the hoist they are an expansion's, whose rows are one row: a value
            # that is written in place keeps them)
            if maps > 0 and not written[p.n_in + k + maps]:
                counts = _expand_counts(p, k)
        # A real broadcast has more elementwise work than its source. This
        # cost rule covers every positive shape, not a benchmark dimension.
        if counts[0] > counts[1] and counts[1] > 0:
            var source = p.args[p.a_at[k]]
            for j in range(maps):  # driver-loop: over the chain's maps, in their order
                _append(p, k + 1 + j, q, p.code[k + 1 + j], [source], _ints(p, k + 1 + j))
                origins.append(plan.source_nodes[k + 1 + j])
                source = p.n_in + k + j
            _append(p, k, q, p.code[k], [source], _ints(p, k))
            origins.append(plan.source_nodes[k])
            plan.map_elements_before += maps * counts[0]
            plan.map_elements_after += maps * counts[1]
            changed += maps
            k += maps + 1
        else:
            _append(p, k, q, p.code[k], _args(p, k), _ints(p, k))
            origins.append(plan.source_nodes[k])
            k += 1
    q.outs = p.outs.copy()
    plan.program = q^
    plan.source_nodes = origins^
    plan.record("broadcast_map_hoist", p.n_nodes(), changed)


def value_source(p: OpsProgram, reference: Int) -> Int:
    """The value whose words `reference` may share: itself, or, through views that keep no copy of their own, the value
    they are views of (an input's reference, a node's, or a parameter's negative one)."""
    var at = reference
    while at >= p.n_in:  # driver-loop: over a chain of views
        var node = at - p.n_in
        if not op_is_view(p.code[node], p.a_at[node + 1] - p.a_at[node]) or _life(p, node) != OPL_SHARES:
            return at
        at = p.args[p.a_at[node]]
    return at


def program_placement(p: OpsProgram) -> SlotPlacement:
    """THE MEMORY PLAN of an inference run of `p` (lane w1130; autograd/program_inference_metadata.mojo `SlotPlacement`
    carries it out): for each node, the values whose storage nothing reads once it has run, from what each operation
    declares of its operands' storage (autograd/op_declared.mojo `op_lifetime`) and from the graph. No shape, size, vendor
    or address enters it, so every library places every run of the program alike.

      a value is read last by its last reader that keeps nothing (OPL_OWN);
      through a reader whose own value may share its words (OPL_SHARES) it is read until THAT value's last reader;
      an output, and everything an output's words may be, to the run's end;
      the operands and the value of an operation that keeps an operand (OPL_KEEPS) or is undeclared, to the run's end;
      the operands of a call that writes nothing (OPL_LENDS, lane w1251) to the run's end, its value to its last reader;
      and no value's storage is handed back before the last undeclared operation has run: such an operation may write an
      operand in place, and the write finds the views it must reach by the addresses of the graph's nodes, a dead value's
      among them (autograd/op_declared.mojo, OPL_UNDECLARED). Behind it no write is made, and an address is a value's own
      for as long as something reads it."""
    var n = p.n_nodes()
    var values = p.n_values()
    var last = _last_readers(p, List[Bool]())
    # lane w1390, THE IN-PLACE FORM (`in_place_operands`): the operand a map overwrites is handed back by the node BEFORE
    # the map, last of that node's values, so the one slot the map takes is its operand's
    var over = in_place_operands(p, last)
    # by value: the node it is handed back after (n: never), and whether that is the map's own hand-back
    var after = List[Int](length=values, fill=n)
    var early = List[Bool](length=values, fill=False)
    for v in range(values):  # driver-loop: over the program's values
        after[v] = min(last[v], n)
    for node in range(1, n):  # driver-loop: over the operations: a map's own operand goes one node sooner
        if over[node] >= 0:
            after[over[node]] = node - 1
            early[over[node]] = True
    # by node: the values that die once it has run
    var dies_at = List[Int](length=n + 1, fill=0)
    for v in range(values):  # driver-loop: over the program's values
        if after[v] < n:
            dies_at[after[v] + 1] += 1
    for node in range(n):  # driver-loop: over the operations: the counts to starts
        var before = dies_at[node]
        dies_at[node + 1] += before
    var dies = List[Int](length=dies_at[n], fill=0)
    var filled = List[Int](length=n, fill=0)
    for v in range(values):  # driver-loop: over the program's values: the ones handed back after their last reader
        if after[v] < n and not early[v]:
            var node = after[v]
            dies[dies_at[node] + filled[node]] = v
            filled[node] += 1
    for v in range(values):  # driver-loop: over the program's values: a map's own operand, last of the node before it
        if early[v]:
            var node = after[v]
            dies[dies_at[node] + filled[node]] = v
            filled[node] += 1
    return SlotPlacement(dies_at^, dies^)


#: lane w1390, THE IN-PLACE FORM OF AN ELEMENTWISE MAP, in an inference run. Where the graph proves that a map is the one
#: reader of its operand, the map's value takes the operand's own storage: the run holds one value where it held two.
#: THE DEFAULT, BY JUDGMENT (Fable, lane w1390, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"; no A/B
#: owed): `-D MOJOLEARN_GRAPH_IN_PLACE_OFF=1` ends it (the operand is handed back after the map, as before). THE
#: REASONING: the same launch computes the same words, st(y, t, f(ld(x, t))), with y and x one buffer; a launch that names
#: one buffer as its source and its destination is what a dense layer's softmax already is on every library
#: (autograd/tape.mojo `_linear_to`: "in place, as the MLP trainer's _act_launch"). No launch, wait, copy or test is added
#: to a run: the plan lists the operand one node sooner (`program_placement`), and the existing hand-back does the rest.
#: EVERY EXECUTOR, READ (audit w1399; no launch is written for the form, so none can name one owner twice: the two addresses
#: are two words of one `Args`, as in the trainers' in-place launches, sequence/mlp_fit.mojo `_act_launch`, whose exponential IS
#: OP_AG_UNARY_FWD with p0 = p1): HostExec `_host_apply`, one element after another within a task and no element in two
#: tasks; DeviceExec on NVIDIA, AMD and Apple `seq_kernel`, a thread an element, and for OP_AG_UNARY_FWD above 511 words
#: `ag_vec4_kernel`, a thread's four words loaded before the four are stored and its last words one by one; `fast` builds
#: run the same bodies. Run for every admitted operation by checks/native_tests/program_extent_check.mojo (G).
comptime GRAPH_IN_PLACE = not is_defined["MOJOLEARN_GRAPH_IN_PLACE_OFF"]()


def _plain_map(p: OpsProgram, k: Int) -> Bool:
    """Whether node k is an elementwise map of ONE operand whose forward takes exactly one slot of the tape, its value's,
    and then queues one launch in which thread t reads word t of the operand and writes word t of the value. READ FOR
    EACH (lane w1390): relu, sigmoid, tanh, exp, log, sqrt, scale (6..12): autograd/tape.mojo `_unary_to` (`_use`, which
    takes no slot: a pending view fills its own buffer; `_alloc`; OP_AG_UNARY_FWD); erf .. reciprocal (48..64) and pow
    by a number (65 of one operand): autograd/import_api.mojo `imp_unary` (`value_of`, `reserve`, OP_IMP_UNARY_FWD; the
    kept word's second slot is a recording tape's alone). The kernels' bodies: autograd/op_declared.mojo OPD_WORD_MAP."""
    if p.a_at[k + 1] - p.a_at[k] != 1:
        return False
    return (p.code[k] >= OPC_RELU and p.code[k] <= 12) or (p.code[k] >= 48 and p.code[k] <= 65)


def _plain_value(p: OpsProgram, value: Int) -> Bool:
    """Whether `value` is a node's value whose words BEGIN the one slot its own node took: never a piece inside a larger
    buffer (a map that writes word t at the buffer's start while it reads word t of a piece further in would read words
    it has written), never another value's buffer. A `_plain_map`'s, or a dense layer's (19:
    autograd/tape.mojo `_linear_to`: `_alloc`, then `_record` of that buffer; not in a `fast` build, where a marked
    product is another routine's answer, autograd/program_half_fast.mojo). An input is not: it may be a lender's words."""
    if value < p.n_in:
        return False
    if _plain_map(p, value - p.n_in):
        return True
    comptime if not FAST_BUILD:
        if p.code[value - p.n_in] == OPC_LINEAR:
            return True
    return False


def in_place_operands(p: OpsProgram, last: List[Int]) -> List[Int]:
    """By node of `p`: the value whose storage the node's own value may take (-1: none), for an INFERENCE run placed with
    `last` (`_last_readers`). Node k takes its operand x's storage when ALL of these hold:
      k is a `_plain_map`: its one allocation is its value and its one launch reads word t before it writes word t;
      x is a `_plain_value`: it owns dense storage of its own;
      exactly one reference of the whole program names x, and it is k's (no second reader, no output: the graph's proof);
      `last[x]` is k: the placement's own rules hand x back right after k (no view of x lives on, no operation keeps it,
        no undeclared operation runs later and finds it by its address).
    HOW IT IS CARRIED OUT (`program_placement`): x is handed back when the node before k has run, last of that node's
    values, so that x's slot is the next one taken; k's value takes it, and `Tape._alloc` answers the same buffer (a value
    of x's own extent never grows the slot). Were the slot on top another one (x's node took a second slot), k's value
    lies elsewhere and x's words are untouched until k's launch is queued, k taking no second slot: the answer is the same
    words either way. A TRAINING STEP takes no such form: its hand-back clears the node's record of the address
    (autograd/program_step_record.mojo `StepPlacement.ran`), which the map has yet to read, and a map's backward reads
    its operand or its value. Once a plan."""
    var n = p.n_nodes()
    var over = List[Int](length=n, fill=-1)
    comptime if GRAPH_IN_PLACE:
        var uses = _use_counts(p, 2)
        for k in range(1, n):  # driver-loop: over the operations, once a plan
            if not _plain_map(p, k):
                continue
            var x = p.args[p.a_at[k]]
            if x >= p.n_in and uses[x] == 1 and last[x] == k and _plain_value(p, x):
                over[k] = x
    return over^


def _last_readers(p: OpsProgram, kept: List[Bool]) -> List[Int]:
    """By value of `p`: the last node that reads its storage in a placed run, by `program_placement`'s rules (its
    docstring); the node count for a value that lives to the run's end. `program_placement`'s own first half, a function
    since lane w1200 because duplicate elimination reads the same lifetimes (`_merge_equal`): one statement of them.
    `kept`: empty for an inference run; for a training step, by value, the values a backward reads (`step_record`): each
    lives to the step's end, and so, by the rule of views, does what its words may be."""
    var n = p.n_nodes()
    var values = p.n_values()
    # the last node that reads each value's storage (n: the run's end); a value nothing reads goes with its own node
    var last = List[Int](length=values, fill=0)
    for node in range(n):  # driver-loop: over the operations
        last[p.n_in + node] = node
    for i in range(len(p.outs)):  # driver-loop: over the program's outputs
        if p.outs[i] >= 0:
            last[p.outs[i]] = n
    for v in range(len(kept)):  # driver-loop: over a step's values (none for an inference run)
        if kept[v]:
            last[v] = n
    var writer = 0  # the last undeclared operation (0: none, or the first node; nothing dies before it either way)
    var k = n - 1
    while k >= 0:  # driver-loop: over the operations, last to first: each one's own value is settled before its operands
        var life = _life(p, k)
        var until = n
        if life == OPL_OWN:
            until = k
        elif life == OPL_SHARES:
            until = last[p.n_in + k]
        elif life == OPL_LENDS:
            # lane w1251, a call that writes nothing (autograd/op_declared.mojo OPL_LENDS): its operands to the run's
            # end (`until` stays n), its own value as an OPL_OWN operation's: to its last reader, which the walk has
            # settled already (a value nothing reads goes with its own node)
            pass
        else:
            last[p.n_in + k] = n
            if life == OPL_UNDECLARED:
                writer = max(writer, k)
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            if r >= 0:
                last[r] = max(last[r], until)
        k -= 1
    for v in range(values):  # driver-loop: over the program's values
        last[v] = max(last[v], writer)
    return last^


def _fold_scales(mut plan: ProgramOptimization, mut removable: List[Bool], trainable: List[Bool]):
    """`fast` alone, behind its define (autograd/program_optimize_fast.mojo `fast_scale_fold`: a scale of a scale is one
    scale by the product of the factors, another rounding). The dispatch only: no `identical` build compiles a statement
    of this body. Before `_prune`, which removes the scales it leaves unread."""
    comptime if FAST_BUILD:
        from autograd.program_optimize_fast import GRAPH_FAST_SCALE_FOLD, fast_scale_fold
        comptime if GRAPH_FAST_SCALE_FOLD:
            var p = plan.program.copy()
            var held = _held_values(p, trainable, False)
            var changed = fast_scale_fold(p, held, removable)
            var before = p.n_nodes()
            plan.program = p^
            plan.record("fast_scale_fold", before, changed)
    return


def _fold_numbers(mut plan: ProgramOptimization, mut removable: List[Bool], trainable: List[Bool]):
    """An operation of constants as its answer (lane w1453; GRAPH_NUMBER_FOLD above; autograd/number_fold.mojo
    `numbers_folded`): the dispatch. Before `_prune`, which removes the constants it leaves unread. The node count and
    every node's place are kept, so `removable` and the plan's sources hold. A plan in which nothing folds is not
    rebuilt and records nothing."""
    comptime if GRAPH_NUMBER_FOLD:
        var p = plan.program.copy()
        var held = _held_values(p, trainable, _through_gradients())
        var before = p.n_nodes()
        var changed = numbers_folded(p, held, removable)
        if changed > 0:
            plan.program = p^
            plan.record("number_fold", before, changed)
    return


def _half_products(mut plan: ProgramOptimization, trainable: List[Bool]):
    """`fast` alone, behind its define (autograd/program_optimize_fast.mojo `fast_half_products`: products that may read
    their operands in half precision are marked). The dispatch only: no `identical` build compiles a statement of this
    body. `_held_values` with every value a gradient may flow through, whatever the merges' define says."""
    comptime if FAST_BUILD:
        from autograd.program_optimize_fast import GRAPH_FAST_PRECISION, fast_half_products
        comptime if GRAPH_FAST_PRECISION:
            var p = plan.program.copy()
            var held = _held_values(p, trainable, False)
            var before = p.n_nodes()
            var marked = fast_half_products(p, held)
            plan.program = p^
            plan.record("fast_half_products", before, marked)
    return


def _rank_two(p: OpsProgram, known: List[Bool], reference: Int) -> Bool:
    """Whether the value `reference` names is a MATRIX (rank 2) at every run of `p`, by the description alone
    (`_fuse_linear`, WHAT IS PROVED). A parameter of two dims (a parameter keeps its shape at every replay); a node
    already found to be one (`known`, by node). A program INPUT is not: a run with other shapes may hand another rank
    (`_fixed_shape`'s note)."""
    if reference < 0:
        return len(_fixed_shape(p, reference)) == 2
    if reference < p.n_in:
        return False
    return known[reference - p.n_in]


def _fuse_linear(mut plan: ProgramOptimization, trainable: List[Bool]):
    """MATMUL, THEN A BIAS ADDED, THEN AN ACTIVATION, AS THE ONE LINEAR NODE (lane w1200b; item 4 of the optimizer's
    list; the reading: ~/mojolearn-evidence/w1200/proofs.md part F). Three launches a layer become one
    (autograd/tape.mojo `_linear_to`: the GEMM with its bias and activation in the epilogue).

    WHAT IS MATCHED. m = matmul(x, W) (code 1), a = add(m, b) (code 2, the product its FIRST operand), and then
    c = relu(a), sigmoid(a) or tanh(a) (codes 6, 7, 8), or nothing; where
      - W is a parameter of fixed shape (K, N) and b a parameter of fixed shape exactly (1, N);
      - x is a matrix at every run (`_rank_two`: a parameter, an explicit two-dim reshape, or the value of an operation
        that keeps or makes a matrix of such values);
      - m is read by a alone, and (with an activation) a by c alone, and neither is an output of the program;
      - none of the three, nor an operand, is held (`_held_values`: written in place, or on a gradient's way).
    The node: code OPC_LINEAR over (x, W, b), its words [activation (0 none, 1 relu, 2 sigmoid, 3 tanh), 0 (the weight
    is (inputs, outputs))], where the last of the three stood, with that node's source.

    WHY THE WORDS ARE EQUAL (an `identical` build takes the define), read through, proofs.md F:
      the product: matmul launches OP_GEMM and LINEAR OP_AGK_GEMM_EPI with the same M, N, K, the same operand strides
        ((K, 1) and (N, 1): both operands dense) and a dense C; whether the launch takes the split order is one rule of
        (M, N, K) for both codes (sequence/gemm_split.mojo `gemm_split_on`), and every other route folds
        acc = fma3(A(m, k), B(k, n), acc), k ascending from +0.0 (`gemm_dot`; sequence/gemm_tiled.mojo's note);
      no contraction: the epilogue is `add(acc, bias[n])` of the FINISHED chain's word (sequence/mlp.mojo
        `gemm_epi_value`, and `_tile_epi`), never a fused multiply-add of the last term with the bias; `acc` is the
        word the unfused product stores and its add loads back (fma3 and add end in ftz; st and ld flush a flushed
        word to itself); the unfused add is `add(ld(m), ld(b at the column))` (autograd/ops.mojo `op_ag_bin_fwd`): the
        same two operands in the same order, which is why the product must be the add's first operand;
      the activation: `act_value` and `_unary` are the same operations on that word (relu: z if z > 0 else +0.0;
        sigmoid and tanh: ftz of the one identical_* function).
    WHAT IS NOT PROVED, AND SO NOT MATCHED: an x whose rank the description does not fix (a program input: a run with
    other shapes may hand a vector or a rank-3 tensor, where matmul and add take the rank-N routes, autograd/
    rankn_bmm.mojo and rankn_fold.mojo, which were not read against LINEAR's matrix view); a bias of another shape
    ((N,): the rank-N add); a bias as the add's first operand; a layer on a gradient's way (LINEAR's backward has its
    own association of the bias gradient: "bits change", every column together: a pass of its own).

    THE DEFAULT since lane w1223's judgment (GRAPH_FUSE_LINEAR's note: three launches for one of the kernel every
    Sequential layer runs, the same words); -D MOJOLEARN_GRAPH_FUSE_LINEAR_OFF=1 ends it. Before the chains: an add and
    an activation after a product would otherwise become a chain of two."""
    var p = plan.program.copy()
    var n = p.n_nodes()
    var held = _held_values(p, trainable, False)
    var uses = _use_counts(p, 2)  # (an output is never "read once")
    # by node: its value is a matrix at every run (`_rank_two`); the node that ends a layer it starts (-1), and the
    # layer's activation word; whether it goes (the product, and the add where an activation follows)
    var matrix = List[Bool](length=n, fill=False)
    var ends = List[Int](length=n, fill=-1)
    var gone = List[Bool](length=n, fill=False)
    var layer_of = List[Int](length=n, fill=-1)
    var act_of = List[Int](length=n, fill=0)
    var changed = 0
    for k in range(n):  # driver-loop: over the operations, first to last
        var code = p.code[k]
        var operands = p.a_at[k + 1] - p.a_at[k]
        var first = p.args[p.a_at[k]] if operands > 0 else 0
        # which values are matrices: the operations read for it (autograd/ops_api.mojo `_op_run_tensors`): the 2-D
        # reshape answers ShapeN.matrix; an explicit two-dim rank-N reshape its dims; matmul of two matrices, add of two
        # matrices, a one-operand map and linear of a matrix keep or make a matrix
        if code == OPC_RESHAPE:
            matrix[k] = True
        elif code == OPC_RESHAPE_N:
            matrix[k] = len(_fixed_shape(p, p.n_in + k)) == 2
        elif (code == OPC_MATMUL or code == OPC_ADD) and operands == 2:
            matrix[k] = _rank_two(p, matrix, first) and _rank_two(p, matrix, p.args[p.a_at[k] + 1])
        elif operands == 1 and (op_declares(code) & OPD_WORD_MAP) != 0:
            matrix[k] = _rank_two(p, matrix, first)
        elif code == OPC_LINEAR and operands >= 2:
            matrix[k] = _rank_two(p, matrix, first)
        if code != OPC_MATMUL or operands != 2 or held[p.n_in + k] or uses[p.n_in + k] != 1 or k + 1 >= n:
            continue
        var x = first
        var w = p.args[p.a_at[k] + 1]
        if not _rank_two(p, matrix, x) or w >= 0 or held[_held_at(p, x)] or held[_held_at(p, w)]:
            continue
        var w_dims = _fixed_shape(p, w)
        if len(w_dims) != 2:
            continue
        # the add: the next reader of the product; it must be the node that names it FIRST, with a (1, N) parameter
        var add_at = -1
        for j in range(k + 1, n):  # driver-loop: over the later operations: the product's one reader
            if p.a_at[j + 1] - p.a_at[j] > 0:
                var named = False
                for i in range(p.a_at[j], p.a_at[j + 1]):  # driver-loop: over operand references
                    if p.args[i] == p.n_in + k:
                        named = True
                if named:
                    add_at = j
                    break
        if add_at < 0 or p.code[add_at] != OPC_ADD or p.a_at[add_at + 1] - p.a_at[add_at] != 2:
            continue
        if p.args[p.a_at[add_at]] != p.n_in + k or held[p.n_in + add_at]:
            continue
        var b = p.args[p.a_at[add_at] + 1]
        if b >= 0 or held[_held_at(p, b)]:
            continue
        var b_dims = _fixed_shape(p, b)
        if len(b_dims) != 2 or b_dims[0] != 1 or b_dims[1] != w_dims[1]:
            continue
        # the activation: the add's one reader, where it is relu, sigmoid or tanh of it
        var last_at = add_at
        var act = 0
        if uses[p.n_in + add_at] == 1:
            for j in range(add_at + 1, n):  # driver-loop: over the later operations: the add's one reader
                if p.a_at[j + 1] - p.a_at[j] == 1 and p.args[p.a_at[j]] == p.n_in + add_at:
                    if not held[p.n_in + j]:
                        if p.code[j] == OPC_RELU:
                            act = 1
                        elif p.code[j] == OPC_SIGMOID:
                            act = 2
                        elif p.code[j] == OPC_TANH:
                            act = 3
                    if act != 0:
                        last_at = j
                    break
                var reads = False
                for i in range(p.a_at[j], p.a_at[j + 1]):  # driver-loop: over operand references
                    if p.args[i] == p.n_in + add_at:
                        reads = True
                if reads:
                    break
        gone[k] = True
        if last_at != add_at:
            gone[add_at] = True
        ends[last_at] = k
        layer_of[last_at] = add_at
        act_of[last_at] = act
        changed += 2 if last_at != add_at else 1
    if changed == 0:
        # (lane w1218: the pass says it ran and rewrote nothing, as every other pass does: Program.validate reads the
        # last row for the pass's name, autograd/program_validate.mojo)
        plan.record("linear_fusion", n, 0)
        return
    var q = _header(p)
    var refs = List[Int]()
    var origins = List[Int]()
    for i in range(p.n_in):  # driver-loop: over input reference identity
        refs.append(i)
    for k in range(n):  # driver-loop: over the operations: the description with each layer as one node
        if ends[k] >= 0:
            # the layer that ends here: linear(x, W, b) with its activation word
            var product = ends[k]
            var x = p.args[p.a_at[product]]
            var w = p.args[p.a_at[product] + 1]
            var b = p.args[p.a_at[layer_of[k]] + 1]
            q.code.append(OPC_LINEAR)
            q.args.append(x if x < 0 else refs[x])
            q.args.append(w)
            q.args.append(b)
            q.ints.append(act_of[k])
            q.ints.append(0)
            q.end_node()
            refs.append(q.n_values() - 1)
            origins.append(plan.source_nodes[k])
            continue
        if gone[k]:
            refs.append(-1)  # (read by its own layer alone)
            continue
        var args = _args(p, k)
        for j in range(len(args)):  # driver-loop: over remap graph references
            if args[j] >= 0:
                args[j] = refs[args[j]]
        refs.append(q.n_values())
        origins.append(plan.source_nodes[k])
        _append(p, k, q, p.code[k], args, _ints(p, k))
    for i in range(len(p.outs)):  # driver-loop: over remap outputs
        var r = p.outs[i]
        q.outs.append(r if r < 0 else refs[r])
    plan.program = q^
    plan.source_nodes = origins^
    plan.record("linear_fusion", n, changed)


def _chain_through(trainable: List[Bool]) -> Bool:
    """Whether the chains of this description may stand on a gradient's way (lane w1199): the description of a TRAINING
    STEP (`trainable` not empty: a fit, whose backward is the tape's first-order one), in a build with the experiment's
    define. THE ONE PLACE that says it. It is the step record's condition: `step_record` describes exactly such a step
    (a fit's: forward, loss, the first-order backward, the update), and `_fuse_chains` makes the record where this
    answers True and reads everything else from it."""
    comptime if GRAPH_CHAIN_BACKWARD:
        return len(trainable) > 0
    else:
        return False


def _chain_carries(record: StepRecord, r: Int) -> Bool:
    """Whether a gradient may flow to operand reference `r` in the training step `record` describes (lane w1199; pointed
    at the step record by lane w1200b): a value's `flows`, a parameter's `trained`. THE ONE PLACE that says which values
    the step differentiates, for `_fuse_chains`. (Lane w1199 wrote "held and not written" from `_held_values`: held is
    written or flows, so that is `flows` of a value not written; a step never reads a written operand, so the two agree
    on every operand this is asked of.)"""
    if r >= 0:
        return record.flows[r]
    return -r - 1 < len(record.trained) and record.trained[-r - 1]


def _chain_order_kept(p: OpsProgram, before: List[Int], record: StepRecord, last_reader: List[Int], j: Int) -> Bool:
    """Whether the chain that ends at node j may end later (at the node being read, whose own readings `last_reader`
    already holds): no operand of its steps that a gradient may flow to has another reader after j (`_fuse_chains`, THE
    ORDER OF A GRADIENT'S TERMS). `last_reader`: by value, then by parameter (`_held_at`), the last node so far that
    reads it. One walk over the chain's steps (at most six), once a join."""
    var at = j
    while at >= 0:  # driver-loop: over one chain's steps, last to first
        var register = -1 if before[at] < 0 else p.n_in + before[at]
        for i in range(p.a_at[at], p.a_at[at + 1]):  # small-loop(a step's one or two operands)
            var r = p.args[i]
            if r == register and register >= 0:
                continue  # (the step before it: read by this step alone)
            if _chain_carries(record, r) and last_reader[_held_at(p, r)] > j:
                return False
        at = before[at]
    return True


def _fuse_chains(mut plan: ProgramOptimization, trainable: List[Bool]):
    """A CHAIN OF ELEMENTWISE STEPS BECOMES ONE NODE (lane w1176; the file's note, (1); autograd/op_declared.mojo THE
    CHAIN'S WORDS).

    A STEP is a node `op_chain_step` admits (a map of one operand, or one of the four elementwise pairs, with words the
    session admits) that no pass may touch for another reason: its value is not held (`_held_values`: written in place,
    or on a gradient's way), and neither is any operand of it. THE OPERANDS' REASON: the chain reads every operand where
    its LAST step stands, later than the steps before it did; a value an operation may write in place could change in
    between, so a step never reads one (a parameter a step's state operation writes, a function's INOUT array, a view
    of either: `_written_values` names them all).

    A step JOINS the chain of the step before it when that step's value is read by this node alone (both operands of
    x op x count) and is no output of the program: then nothing else can see that the value was never stored. Of two
    operands that both end chains, the first is joined and the second is read as an operand (its own chain ends there,
    before this one's node). A chain holds at most CHAIN_MAX_STEPS steps, CHAIN_MAX_FLOAT_STEPS of them with
    floating-point parameters: what one launch's argument slots carry; a longer run is cut there, and the rest starts
    the next chain. A chain of one step stays the operation it was.

    A REDUCTION ENDS A CHAIN (lane w1199, with its define): a sum or a mean in a form `op_chain_fold` admits, whose
    operand is the last step of a chain, read by it alone and no output, is that chain's last step (beyond the
    CHAIN_MAX_STEPS); nothing joins after it. Its words are the recorded reduction's.

    THE NODE stands where its last step stood and takes its source node; the steps before it go. Every other node keeps
    its place among the others, so no random operation's order moves.

    THE ORDER OF A GRADIENT'S TERMS (lane w1199). Without `_chain_through` a step is off every gradient's way (its value
    and its operands are not held), so no gradient's sum changes. With it (a training step's description, the
    experiment's define) a step may be on a gradient's way: only a value written in place still bars it. The term such a
    step adds to an operand's gradient then moves to the place of the chain's last step, and a gradient is summed over a
    value's readers by their creation order: so a chain takes a next step only where no operand of its steps that a
    gradient may flow to (`_chain_carries`) has another reader between the chain's end and that step, the step itself
    included (`_chain_order_kept`). Every reader then keeps its place among that value's readers: each sum is the same
    sum in the same order (the proof: ~/mojolearn-evidence/w1199/proofs.md, section 4). The chain's first word carries
    CHAIN_THROUGH, by which the session knows a training step's chain (autograd/chain_api.mojo `chain_through`).
    No shape is read: whether the one launch serves a run is decided when the node runs.

    THE STEP RECORD (lane w1200b). With `through` the pass reads THE record of the step (`step_record`): `written` (what
    still bars a step) and `flows` / `trained` (`_chain_carries`); it derives neither itself."""
    var p = plan.program.copy()
    var n = p.n_nodes()
    # lane w1199 (THE ORDER OF A GRADIENT'S TERMS): `through`: a step may be on a gradient's way; then the record's
    # `written` is what still bars a step, and `last_reader` holds, by value then by parameter, the last node so far
    # that reads it. Without it: an empty record and an empty list, once a pass of a plan.
    # Lane w1218: with `through` the held values are READ FROM THAT RECORD (`_held_of`); the pass made `_held_values`
    # and then the record, which walks the description for `written` and `flows` a second time.
    var through = _chain_through(trainable)
    var record = StepRecord(0, 0, 0)
    var last_reader = List[Int]()
    var held = List[Bool]()
    if through:
        record = step_record(p, trainable)
        last_reader = List[Int](length=p.n_values() + len(p.params), fill=-1)
        held = _held_of(record)
    else:
        held = _held_values(p, trainable, False)
    var uses = _use_counts(p, 1)
    # per node: whether it is a step; the step before it in its chain (-1: it starts one); its chain's steps up to it;
    # those of them that carry floats; whether it is the last step of its chain so far
    var is_step = List[Bool](length=n, fill=False)
    var before = List[Int](length=n, fill=-1)
    var length = List[Int](length=n, fill=0)
    var floats = List[Int](length=n, fill=0)
    var last = List[Bool](length=n, fill=False)
    var folds = List[Bool](length=n, fill=False)  # (lane w1199: the node is a reduction that may end a chain)
    for k in range(n):  # driver-loop: over the operations, first to last: each step joins a chain or starts one
        var operands = p.a_at[k + 1] - p.a_at[k]
        var ni = p.i_at[k + 1] - p.i_at[k]
        var nf = p.f_at[k + 1] - p.f_at[k]
        var first = p.ints[p.i_at[k]] if ni > 0 else 0
        var f0 = Float32(0)
        var f1 = Float32(0)
        if nf > 0:
            f0 = p.fs[p.f_at[k]]
        if nf > 1:
            f1 = p.fs[p.f_at[k] + 1]
        if through:
            for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references (every node's, a step or not)
                last_reader[_held_at(p, p.args[i])] = k
        if op_chain_step(p.code[k], operands, ni, first, nf, f0, f1) == CHAIN_STEP_NONE:
            # lane w1199: no step; a reduction that may end a chain is read on as one (it joins a chain as its last
            # step, or stays the operation it was)
            comptime if GRAPH_CHAIN_FOLD:
                folds[k] = op_chain_fold(p.code[k], operands, ni, first)
            if not folds[k]:
                continue
        # (the certain form of lane w1199's choice between the two bars: named first, then tested)
        var barred = held[p.n_in + k]
        if through:
            barred = record.written[p.n_in + k]
        if barred:
            continue
        var free = True
        for i in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a step's one or two operands)
            var operand_at = _held_at(p, p.args[i])
            var operand_barred = held[operand_at]
            if through:
                operand_barred = record.written[operand_at]
            if operand_barred:
                free = False
        if not free:
            continue
        is_step[k] = True
        length[k] = 1
        floats[k] = 1 if op_chain_floats(p.code[k]) else 0
        last[k] = True
        for i in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a step's one or two operands): the chain it may join
            var r = p.args[i]
            if r < p.n_in:
                continue  # (an input or a parameter)
            var j = r - p.n_in
            if not is_step[j] or not last[j] or folds[j]:
                continue  # (lane w1199: nothing joins a chain after its reduction)
            var mine = 0  # how many of this node's operands are that value
            for each in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a step's one or two operands)
                if p.args[each] == r:
                    mine += 1
            if uses[r] != mine:
                continue  # (another node, or the caller, reads it: it stays a value of its own)
            if not folds[k] and (length[j] >= CHAIN_MAX_STEPS or floats[j] + floats[k] > CHAIN_MAX_FLOAT_STEPS):
                continue  # (a reduction is the step after the last of at most CHAIN_MAX_STEPS)
            if through and not _chain_order_kept(p, before, record, last_reader, j):
                continue  # (a term of a gradient's sum would change its place: the file's note of this function)
            before[k] = j
            length[k] = length[j] + 1
            floats[k] += floats[j]
            last[j] = False
            break
    # the steps that go: every step of a chain of two or more but its last
    var gone = List[Bool](length=n, fill=False)
    for k in range(n):  # driver-loop: over the operations
        if is_step[k] and last[k] and length[k] >= 2:
            var at = before[k]
            while at >= 0:  # driver-loop: over one chain's steps, last to first
                gone[at] = True
                at = before[at]
    var q = _header(p)
    var refs = List[Int]()
    var origins = List[Int]()
    var changed = 0
    for i in range(p.n_in):  # driver-loop: over input reference identity
        refs.append(i)
    for k in range(n):  # driver-loop: over the operations: the description with each chain as one node
        if gone[k]:
            refs.append(-1)  # (read by its own chain alone)
            continue
        if not (is_step[k] and last[k] and length[k] >= 2):
            var args = _args(p, k)
            for j in range(len(args)):  # driver-loop: over remap graph references
                if args[j] >= 0:
                    args[j] = refs[args[j]]
            refs.append(q.n_values())
            origins.append(plan.source_nodes[k])
            _append(p, k, q, p.code[k], args, _ints(p, k))
            continue
        # the chain that ends at k: its steps, first to last
        var members = List[Int](length=length[k], fill=0)
        var at = k
        var slot = length[k] - 1
        while at >= 0:  # driver-loop: over one chain's steps, last to first
            members[slot] = at
            slot -= 1
            at = before[at]
        var operands = List[Int]()  # the chain's operands (references of the new description), each once
        var ints = List[Int]()
        ints.append(length[k] + (CHAIN_THROUGH if through else 0))
        var previous = -1  # the value of the step before (a reference of the old description)
        q.code.append(OPC_CHAIN)
        for m in range(len(members)):  # driver-loop: over one chain's steps, first to last
            var node = members[m]
            var count = p.a_at[node + 1] - p.a_at[node]
            ints.append(p.code[node])
            for which in range(2):  # small-loop(a step's two operand words)
                if which >= count:
                    ints.append(CHAIN_NONE)
                    continue
                var r = p.args[p.a_at[node] + which]
                if previous >= 0 and r == previous:
                    ints.append(CHAIN_REG)
                    continue
                var mapped = r if r < 0 else refs[r]
                if previous < 0 and which == 0:
                    operands.append(mapped)  # (the first step's first operand: the register's first word, operand 0)
                    ints.append(CHAIN_REG)
                    continue
                if previous < 0 and r == p.args[p.a_at[node]]:
                    ints.append(CHAIN_REG)  # (the first step reads its one operand twice: x op x)
                    continue
                var found = -1
                for o in range(len(operands)):  # small-loop(a chain's operands: at most seven)
                    if operands[o] == mapped:
                        found = o
                if found < 0:
                    found = len(operands)
                    operands.append(mapped)
                ints.append(found)
            ints.append(p.i_at[node + 1] - p.i_at[node])
            for i in range(p.i_at[node], p.i_at[node + 1]):  # driver-loop: over the step's recorded integers
                ints.append(p.ints[i])
            ints.append(p.f_at[node + 1] - p.f_at[node])
            for i in range(p.f_at[node], p.f_at[node + 1]):  # driver-loop: over the step's recorded floats
                q.fs.append(p.fs[i])
            previous = p.n_in + node
        for o in range(len(operands)):  # small-loop(a chain's operands: at most seven)
            q.args.append(operands[o])
        for i in range(len(ints)):  # driver-loop: over the chain's words
            q.ints.append(ints[i])
        q.end_node()
        refs.append(q.n_values() - 1)
        origins.append(plan.source_nodes[k])
        changed += length[k] - 1
    for i in range(len(p.outs)):  # driver-loop: over remap outputs
        var r = p.outs[i]
        q.outs.append(r if r < 0 else refs[r])
    plan.program = q^
    plan.source_nodes = origins^
    plan.record("elementwise_chain_fusion", n, changed)


def program_without_repeats(p: OpsProgram, trainable: List[Bool]) -> ProgramOptimization:
    """What the default run of `p` (`trainable` empty) or the step of a fit that trains `trainable` reads: `p` with its
    repeated operations gone and nothing else changed (`_duplicates`).

    IT REMOVES WORK ONLY, so it is the default without a timing (docs/apple-fast/EXPERIMENTS.md
    MOJOLEARN_GRAPH_DUPLICATES_OFF). Every operation left is one the captured program held, with its own words, in the
    program's order, on operands that hold the same words, through the same kernel; none is added. A view two readers
    shared is filled once at most where two equal views were filled once each. An operation that would read one storage
    for two, and copy or refuse it, keeps the two (`_read_together`). No fallback and no vendor's path is involved: the
    run calls the operations it called, some of them fewer times. What it costs: this walk, once a program and once a
    set of trained parameters. STORAGE (lane w1200): a repeated operation is made one only while the first one's value
    is still held where the second would run (`_merge_equal`, THE LIFETIME RULE), so at every operation of a placed run
    the values held are values the captured run held there, fewer of them; a fit's step holds every value to its end
    and holds one fewer for each merge. What is NOT proved is the slots' reserved bytes: a slot keeps what the largest
    value it ever carried needed, and which slot a value takes follows the order of the hand-backs, which a merge
    changes (~/mojolearn-evidence/w1200/proofs.md, part D, the last paragraph: the count that decides it)."""
    var plan = ProgramOptimization(p)
    _duplicates(plan, trainable)
    return plan^


def _passes(mut plan: ProgramOptimization, trainable: List[Bool]):
    """The graph passes, in their order, over the description `plan` holds. `trainable`: empty for an inference run;
    for a training step, one Bool a parameter (`_held_values`)."""
    # (lane w1223: the first two are `fast`'s defaults now, each ended by its `_OFF` define, which means nothing in an
    # `identical` build; the old opt-in words are still refused there, so an old command line says what it meant)
    comptime assert FAST_BUILD or not is_defined["MOJOLEARN_GRAPH_FAST_TRAIN_MERGE"](), "MOJOLEARN_GRAPH_FAST_TRAIN_MERGE is a `fast` relaxation: an `identical` build does not take it"
    comptime assert FAST_BUILD or not is_defined["MOJOLEARN_GRAPH_FAST_SCALE_FOLD"](), "MOJOLEARN_GRAPH_FAST_SCALE_FOLD is a `fast` relaxation: an `identical` build does not take it"
    comptime assert FAST_BUILD or not is_defined["MOJOLEARN_GRAPH_FAST_PRECISION"](), "MOJOLEARN_GRAPH_FAST_PRECISION is a `fast` relaxation: an `identical` build does not take it"
    # (Removed, lane w1251: the three compile-time refusals of lane w1218, "MOJOLEARN_GRAPH_CHAIN_BACKWARD / _FOLD /
    # _PAIRS needs MOJOLEARN_GRAPH_CHAIN_FUSION". They guarded opt-in defines that meant nothing alone; the chain and
    # its three follow-ons are the default now, each ended by its own `_OFF` define, and the chain's `_OFF` ends the
    # follow-ons with it (GRAPH_CHAIN_BACKWARD and GRAPH_CHAIN_FOLD are written so; the pairs are steps of chains and
    # of nothing else). The old opt-in words are accepted and change nothing.)
    var removable = List[Bool](length=plan.program.n_nodes(), fill=False)
    _views(plan, removable, True, trainable)
    _views(plan, removable, False, trainable)
    _fold_scales(plan, removable, trainable)
    _fold_numbers(plan, removable, trainable)  # (lane w1453: row 3b of THE ORDER OF THE PASSES)
    _prune(plan, removable)
    _hoist_word_maps(plan, trainable)
    _duplicates(plan, trainable)
    # lane w1200b: a product, its bias and its activation as the one LINEAR node (an experiment, default off): after
    # the duplicates, before the half-precision marks (which read linear nodes) and the chains (which would take the
    # add and the activation)
    comptime if GRAPH_FUSE_LINEAR:
        _fuse_linear(plan, trainable)
    # (lane w1195, applied by lane w1200: AFTER every pass that makes, merges or rewrites a matmul or a linear node, a
    # fusion of a product with its bias and activation above all, when one is written; BEFORE the chains and any other
    # pass that hides a map's code inside another node)
    _half_products(plan, trainable)
    comptime if GRAPH_CHAIN_FUSION:
        _fuse_chains(plan, trainable)


#: lane w1218, FOR Program.validate (autograd/program_validate.mojo, lane w1213) AND ANY REPORT: the graph passes by the
#: name each records (`ProgramOptimization.record`), in the order `_passes` runs them (the file's note, THE ORDER OF THE
#: PASSES), and whether THIS build runs each when `_passes` runs: one exported fact a pass, read from the pass's own
#: switch, so a report names no switch itself. (Where `_passes` runs at all is autograd/program_kept.mojo's:
#: GRAPH_DEFAULT_PASSES for a default run and a fit's step; `optimize=True` always.)
comptime GRAPH_PASS_COUNT = 10


def graph_pass_name(which: Int) -> String:
    """The name pass `which` (0 .. GRAPH_PASS_COUNT - 1, in the passes' order) records for itself. (Lane w1453: the
    fold of numbers is the last NUMBER, 9, though it runs between 2 and 3: the nine before it keep the numbers they
    had.)"""
    if which == 0:
        return String("explicit_reshape_chain")
    if which == 1:
        return String("permutation_composition")
    if which == 2:
        return String("fast_scale_fold")
    if which == 3:
        return String("dead_intermediates")
    if which == 4:
        return String("broadcast_map_hoist")
    if which == 5:
        return String("exact_duplicate_elimination")
    if which == 6:
        return String("linear_fusion")
    if which == 7:
        return String("fast_half_products")
    if which == 9:
        return String("number_fold")
    return String("elementwise_chain_fusion")


def graph_pass_on(which: Int) -> Bool:
    """Whether this build runs pass `which` (`graph_pass_name`'s numbering) when the graph passes run: True for the
    five that have no switch of their own; the pass's own compile-time switch for the others.

    Lane w1223: the two `fast` passes' switches are in the marked fast-only module. Its import stands directly under
    this function's `comptime if` (an import under a run-time `if` is refused by the parser: AGENTS.md part 6), which
    is False in every `identical` build; what is left in shared code is the dispatch."""
    comptime if FAST_BUILD:
        from autograd.program_optimize_fast import GRAPH_FAST_SCALE_FOLD, GRAPH_FAST_PRECISION
        if which == 2:
            return GRAPH_FAST_SCALE_FOLD
        if which == 7:
            return GRAPH_FAST_PRECISION
    else:
        if which == 2 or which == 7:
            return False
    if which == 6:
        return GRAPH_FUSE_LINEAR
    if which == 8:
        return GRAPH_CHAIN_FUSION
    if which == 9:
        return GRAPH_NUMBER_FOLD
    return which >= 0 and which < GRAPH_PASS_COUNT


def program_optimize(p: OpsProgram, enabled: Bool = True) -> ProgramOptimization:
    # GRAPH_STRUCTURAL_20261020: the description of an INFERENCE run. Pass rules do not key on tensor dimensions.
    # Views preserve word order, including NaN payloads and signed zero; all rank/element-count validators remain
    # represented. Lane w1176: with the chain of elementwise steps (`_fuse_chains`); a training step has its own entry
    # (`program_optimize_training`), which keeps every pass off a gradient's way.
    var plan = ProgramOptimization(p)
    if enabled:
        _passes(plan, List[Bool]())
    return plan^


def program_optimize_training(p: OpsProgram, trainable: List[Bool]) -> ProgramOptimization:
    """The description of a TRAINING STEP of `p` that trains the parameters `trainable` marks (one Bool a parameter of
    `p`, at least one of them True: a fit trains something): the passes of `program_optimize`, kept off every value a
    gradient may flow through (the file's note, (2)), so that the forward's words, every gradient's sum and every
    random operation's stream are what the captured program's are. An empty `trainable` rewrites nothing."""
    var plan = ProgramOptimization(p)
    if len(trainable) > 0:
        _passes(plan, trainable)
    return plan^


def program_plan(p: OpsProgram, optimize: Bool) -> ProgramPlan:
    """What every prepared run of `p` shares: the passes' description (`p` itself without `optimize`), the inventory its
    replay reads and its placement. Host work over the program's words; made once a program and form, and kept
    (autograd/program_kept.mojo `keep_plan`)."""
    var optimization = program_optimize(p, optimize)
    var replay = PreparedProgramReplay(optimization.program)
    var placement = program_placement(optimization.program)
    return ProgramPlan(optimization^, replay^, placement^)
