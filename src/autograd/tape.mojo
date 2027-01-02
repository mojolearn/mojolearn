# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.memory.alloc import unsafe_alloc
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, dummy_ptr, OP_COPY, OP_FILL, OP_GEMM
from sequence.ops import OP_ACT, OP_ACT_BWD, OP_COLSUM, OP_COLSUM_DIV, OP_GEMM_EPI, OP_SOFTMAX
from sequence.mlp import (
    ACT_IDENTITY, ACT_LOGISTIC, ACT_TANH, ACT_RELU, ACT_SOFTMAX,
    EPI_BIAS_ACT, EPI_L2GRAD, EPI_ACT_BWD,
)
from checks.numerics import identical_div
from autograd.fold import blocked_fold, blocked_fold_finish, fold_block, fold_partials, fold_single_launch, loss_fold
from autograd.loss_launch import ls_launch_terms, ls_launch_vjp, ls_launch_fold_vjp
from autograd.profile import ag_profile_report
from sequence.launch_profile import (
    launch_profile_level, launch_profile_mark, PROFILE_FORWARD, PROFILE_BACKWARD, PROFILE_OTHER,
    PROFILE_KIND_ALL,
)
from autograd.ops import (
    OP_AG_BIN_FWD, OP_AG_BIN_VJP, OP_AG_UNARY_FWD, OP_AG_UNARY_VJP, OP_AG_TRANSPOSE,
    OP_AG_REDUCE_PART, OP_AG_REDUCE_FOLD, OP_AG_REDUCE_VJP, OP_AG_SOFTMAX_FWD,
    OP_AG_SOFTMAX_VJP, OP_AG_ACCUMULATE,
    LEAF, ADD, SUBTRACT, MULTIPLY,
    DIVIDE, RELU, SIGMOID, TANH, EXP, LOG, SQRT, SCALE, TRANSPOSE, RESHAPE,
    REDUCE, SOFTMAX, LOG_SOFTMAX, MATMUL, LINEAR, CUSTOM, AXIS_ALL, AXIS_ROWS, AXIS_COLS,
    ag_fold_block, unary_vjp_reads_input, unary_vjp_reads_output, LOSS_ELEM, LOSS_CE, LOSS_SCE,
    OP_AGK_BIN_VJP_PART, OP_AGK_GEMM_EPI,
    LOSS_REDUCED,
)
from autograd.loss_ops import (
    OP_LS_CE_FWD, OP_LS_CE_VJP, LS_MSE, LS_MAE, LS_HUBER,
    LS_BCE_LOGITS, ls_check_param,
)
from autograd.loss_ops import (
    OP_LS_CE_KEPT_FWD, OP_LS_CE_KEPT_WFWD, OP_LS_CE_KEPT_VJP, OP_LS_CE_KEPT_WVJP, OP_LS_CE_KEPT_MEAN,
)
from autograd.data_ops import OP_AG_DROPOUT_FWD, OP_AG_DROPOUT_VJP, DROPOUT, dropout_args
from std.memory import unsafe_memcmp
from autograd.pass1_ops import OP_P1_SCE_VJP
from autograd.composed_ops import OP_AGC_LINEAR_PAIR, OP_AGC_LINEAR_PAIR_T
from sequence.gemm_tiled import GR_TILE, seq_gemm_route
from autograd.embedding_ops import (
    EMBEDDING, AG_EMB_PLAN_AUTO, AG_EMB_PLAN_SORT, embedding_refuse_shape, embedding_check_words,
    embedding_refuse_ids, embedding_forward_into, embedding_plan, embedding_perm_words, embedding_backward_into,
    embedding_renorm_into,
)
from std.memory import bitcast
# lane ag-rankn-core: rank-N shapes and views (plan AUTOGRAD_RANKN (git history))
from autograd.rankn import (
    ShapeN, RN_MAX_RANK, PERMUTE_N, RN_TAG_FIRST, RN_TAG_END, RN_VIEW_MARK, rn_check, rn_collapse,
    rn_desc_view, rn_normalize_axis,
)
from autograd.rankn_ops import rn_copy_strided, rn_scatter_strided
# lane w1009: a narrow's tag and where its descriptor's first record keeps its shape and strides, for an in-place write
# through a split's or a slice's piece (a kernel file: it imports no tape, and every unit that launches through
# sequence/dispatch.mojo holds it already)
from autograd.rankn_layout_ops import RN_NARROW, RNL_REC_SHAPE
from autograd.import_ops import IMP_TAG_EXPAND  # lane w1040: which nodes are expansions (a kernel file, as the above)
# lane w878: the one upload (and cast) a lazy leaf's first read makes (`Tape.lazy_leaf`): the Session upload's own body
from autograd.cast_ops import upload_cast, upload_cast_i32, cast_resident
from core.cast_in import CastIn
# lane ag-ho-core (H1, plan AUTOGRAD_HIGHER_ORDER (git history)): the node kinds
# the recorded backward adds, whose VJPs the first-order backward runs
from autograd.higher_ops import EXPAND, CLAMP, OP_HO_CLAMP_VJP
from std.sys.compile import is_defined

# Lane w1200b (2026-12-31): GRADIENT BUFFERS TAKEN BY THE BACKWARD AND HANDED BACK AFTER THEIR LAST READER (the training
# step's memory plan across forward AND backward; autograd/program_step_record.mojo; the design and the reading of every
# hazard: ~/mojolearn-evidence/w1200/proofs.md part E). THE DEFAULT since lane w1223's judgment (the reasoning stands
# beside the placement's switch, autograd/program_step_record.mojo GRAPH_STEP_PLACEMENT, whose define this is):
# -D MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF=1 compiles no statement below. `_lazy` is set by a placed fit's step alone: every
# other user of a tape records every node with its buffer, as before. WHAT SUCH A USER PAYS FOR THE PLAN (lane w1233's
# audit, counted from the code): `_record`, one test of the Bool `_lazy` a node that requires a gradient, before the
# allocation it then makes as before; `_backward`, ONE read of `_lazy_count` a backward into a local (`lazy_walk`) and a
# test of that local a walked node, a first-contribution edge and a node of the closing loop, each beside a launch or
# a list store (the walk read the tape's field at each of them before that audit); `_refuse_overlap` and
# `_refuse_seed_overlap`, one read a call. No launch, wait, copy, allocation or list is added to such a graph.
#
# WHAT IT IS. A node recorded while `Tape._lazy` is set (a placed fit's step sets it for the description's values that
# are no output: `StepPlacement.begin` / `ran`) and that requires a gradient records NO gradient buffer (`grad` and
# `own_grad` stay `dummy_ptr()`: such a node is `_lazy_node`). The backward takes its buffer when the node's FIRST
# contribution is written (`_lazy_take`: the place where it wrote into the buffer taken at record time), and hands the
# buffer back once the node's OWN backward has run (`_lazy_release`): the walk is last node first, so every reader of
# the node has contributed by then and nothing reads the buffer again. A step then holds the gradients of the walk's
# frontier, not one buffer a node.
# WHERE THE BUFFERS LIE. Below the walk's scratch mark: a handed-back buffer's slot goes to `_lazy_pool` and serves the
# next first contribution; with the pool empty a new slot is taken at the cursor and exchanged with the slot at the
# mark, and the mark moves up one (the scratch a node already took keeps its buffers: only positions move). The
# exchanges are undone, last first, when the walk ends (`_lazy_end`), so the slots are where the step found them and a
# repeat step takes the same buffer for the same demand (capacities settle after the first step).
# BORROWED BUFFERS (AUTOGRAD_GRAD_ALIAS above). An operand that takes its consumer's buffer as its own holds one more
# reference to it (`_lazy_lend`); the buffer goes back when its LAST holder's backward has run, never its first's.
# WHAT IS NOT KEPT. After the backward a node that took (or borrowed) such a buffer has no gradient: `gradient` refuses
# it as it refuses an unreached intermediate. Leaves, caller storage and every node recorded with `_lazy` clear are as
# before. A second backward on the graph takes fresh buffers (each backward starts every node at `own_grad`).
# BITS: none. Where a gradient lies changes no word; the first contribution is written, later ones added, in the same
# order; no buffer is read before it is written (GRADIENT WRITE INVARIANT in `_backward`).
comptime STEP_LAZY_GRADIENTS = not is_defined["MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF"]()

# Lane w1200b: THE KEPT WORD OF AN ACTIVATION IS THE STEP RECORD'S DECISION (autograd/kept_ops.mojo, track C's experiment
# -D MOJOLEARN_NEURAL_KEEP_INTERMEDIATE; autograd/program_step_record.mojo `StepRecord.word_kept`). The define stored one
# more word a value for EVERY silu, tanh-gelu and mish a gradient flows through. The record decides per value: retain the
# word where the value's own backward runs on the graph the forward recorded; do not make it in a forward whose graph
# is dropped before any backward (STEP_RECOMPUTE: a checkpointed segment's first pass, recorded only to learn what its
# outputs reach: its backward runs on the RECOMPUTED graph, which keeps the word and reads it at once). `forward_only`
# is how the tape carries that decision to the one place that makes the word (autograd/import_api.mojo `imp_unary`):
# said of a graph by who records it to drop it; cleared by reset. No word either way changes (kept_ops.mojo's note).
comptime KEEP_WORDS = is_defined["MOJOLEARN_NEURAL_KEEP_INTERMEDIATE"]()

#: what `Tape.leaf_state` answers: the graph that held the tensor is gone; the tensor's words are made; they are not
#: made yet (a lazy leaf no operation has read)
comptime LEAF_GONE = 0
comptime LEAF_MADE = 1
comptime LEAF_LAZY = 2
#: saved.i0 of a lazy leaf: not 0, so `_gemm_view` refuses to read it through strides by its base-offset test
comptime _LAZY_LEAF_MARK = 0x4C5A4C46

comptime _INFERRED_REFUSAL = "tensor was computed in inference mode (no_grad) and has no graph: call record() and run the forward again to differentiate it"
# THE VERSION COUNTER'S REFUSAL (lane w998a, 2026-12-28; `Tape._refuse_stale`). The first sentence is PyTorch's own
# (2.11.0, read for behaviour: the autograd engine's check of a saved variable's version); what follows names the
# tensor. Replaces "output depends on a tensor marked mutated after it was used: record the graph again", which was
# raised for every tensor recorded from the written one, whether its backward needed the old values or not.
comptime _VERSION_REFUSAL = "RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation"
# lane w1009: a write through a permuted or a sliced view is made (PyTorch writes through every view: `written_in_place`,
# one strided scatter a view in the way). What PyTorch refuses, in its words (torch 2.11.0, read for behaviour), is an
# in-place write of a tensor several of whose elements are one word of memory (an expanded view: a stride of 0 along
# an axis of more than one element, or strides whose reads overlap): this text. It replaces "an in-place write through
# a permuted or sliced view of a tensor is not served".
comptime _VIEW_WRITE_REFUSAL = "RuntimeError: unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation."
# which axes of a written tensor may repeat a word, a bit an axis (`Tape._write_chain`; audit w1040a): none for an
# in-place write; axis 0 for a table that is one row expanded (`_embedding_to`); every one for a FILL, one value to every
# element, which torch makes on a tensor that repeats words (its `fill_` does not ask)
comptime _NO_REPEATS = 0
comptime _ROW_REPEATS = 1
comptime _ANY_REPEATS = (1 << RN_MAX_RANK) - 1
#: lane w1051: the `k` by which `Tape._stale_find` asks a rule set (`BackwardRules.reads`) whether the VJP of a tag reads
#: the integer words the node keeps at saved.p0 WHERE THEY LIE: an embedding's ids, a segment reduction's segment ids.
#: They are no input of the node (no gradient, no edge); a write of their tensor is found by the address the node saved
comptime READS_KEPT_IDS = 1 << 30
#: the `k` for an index the forward TURNED INTO words of its own (flat keys, runs), whose tensor's address the node keeps
#: at saved.p9 (scatter_add, gather, ScatterND, the edge gather): the gradient would not change with a write of the
#: tensor, but PyTorch's node saves the index itself, so its backward after the write is refused and so is this one's
#: (torch 2.11.0, scatter_add: PROVENANCE.md). An indexing by several tensors is an EMBEDDING node over flat ids: its index
#: tensors' addresses are its saved.p1 .. p8 (`Tape.keep_index`)
comptime READS_KEPT_INDEX = READS_KEPT_IDS + 1
# Tape.cross_entropy_classes' reductions: autograd/losses.mojo REDUCTION_MEAN / _SUM / _NONE (losses imports the
# tape, so the words are repeated here)
comptime _CE_MEAN = 0
comptime _CE_SUM = 1
comptime _CE_NONE = 3

# Lane ag-pass5-composed (2026-10-19, PASS5_IDEAS idea 5), default on:
# PASS-THROUGH GRADIENTS ARE BORROWED, NOT COPIED. backward_from's seed
# becomes the root's gradient buffer (no OP_COPY) when the root is a
# tape-owned, non-leaf, non-linear, non-custom node, and the first
# contribution of a same-shape add (either operand) or a subtraction's left
# operand to a once-consumed, tape-owned, non-leaf, non-linear, non-custom
# operand is the add's own gradient buffer (no copy VJP), as the reshape's
# already is. Bits: identical by construction: OP_COPY copies bits, and the
# copy VJP stores ftz(g) where every consumer loads through ld (ftz), so
# every kernel reads the same word; only a host download of an
# intermediate's gradient can differ, where the caller's seed holds a
# subnormal (it then shows the seed's word). Invariant: a borrowed buffer is
# never written during the backward that borrows it (one consumer, no
# in-place backward: linear and custom operands never borrow), and each
# backward first returns every node to its own buffer (_Node.own_grad), so
# a later backward never writes the caller's old seed. gradient() of a
# borrowing node is the buffer it borrowed (for the root, the seed's
# storage). Launches: the composed MLP's seed copy and one copy VJP a layer.
# TOMBSTONE: MOJOLEARN_AUTOGRAD_GRAD_ALIAS_OFF (the copies, arm A; old path, no A/B recorded) deleted 2026-11-15 by
# lane/expdel2-24-neural with the AUTOGRAD_GRAD_ALIAS alias; code recoverable at 4b7b69e04f.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_GRAD_ALIAS_OFF.patch

# Lane ag-pass5-composed (2026-10-19, PASS5_IDEAS idea 4), default on: ONE
# LAUNCH FOR A LINEAR (OR MATMUL) NODE'S BACKWARD GEMMS. When both its
# input and its weight want a gradient and neither product takes the
# 16 x 16 tile (sequence/gemm_tiled.mojo seq_gemm_route: a thin edge or a
# short K, where every output word is one thread's chain with no operand
# reuse), dX, dW and (with AUTOGRAD_PASS3_DB) db run as three index ranges
# of one OP_AGC_LINEAR_PAIR launch (autograd/composed_ops.mojo), each the
# body its own launch runs one thread a cell. A tiled product keeps its own
# launch: the tile's staged reuse costs less than the launch floor saved.
# A few-cell, long-K weight product (the coop GEMM's shape in
# sequence/exec_device.mojo: at most 1024 cells, K >= 32768) is not paired:
# one thread a cell would serialize its K. Bits: identical by construction
# (the same chain per word as the tiled, thin and cell routes, the same
# epilogues; sequence/gemm_tiled.mojo states that contract). Launches: the
# fused MLP's dH + dW2 (+ db2) 2 -> 1 a batch; the composed MLP's matmul
# dX + dW 2 -> 1 a layer above the first.
# TOMBSTONE: MOJOLEARN_AUTOGRAD_PAIR_OFF (separate launches, arm A; old path, no A/B recorded) deleted 2026-11-15 by
# lane/expdel2-24-neural with the AUTOGRAD_PAIR alias; code recoverable at 24924c8fc2.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PAIR_OFF.patch


def _ranges_overlap(a: Int, a_count: Int, b: Int, b_count: Int) -> Bool:
    """Whether the float32 ranges [a, a + a_count) and [b, b + b_count)
    (byte addresses, element counts) share a byte."""
    return a < b + b_count * 4 and b < a + a_count * 4


@fieldwise_init
struct Tensor(ImplicitlyCopyable, Movable):
    """A matrix or scalar recorded by a Tape; scalars have shape (1, 1)."""
    var _owner: Int
    var _generation: Int
    var _index: Int


@fieldwise_init
struct IdsHandle(ImplicitlyCopyable, Movable):
    """Integer row ids recorded by a Tape (Tape.ids): a non-differentiable
    input of Tape.embedding. Not a Tensor: value() and gradient() never
    take it."""
    var _owner: Int
    var _generation: Int
    var _index: Int


@fieldwise_init
struct _Ids(ImplicitlyCopyable, Movable):
    # n int32 ids, their bit patterns in n executor words (caller storage)
    var data: FP
    var n: Int
    # every id is known to lie in [0, checked) (0: not yet checked)
    var checked: Int


@fieldwise_init
struct _Node(ImplicitlyCopyable, Movable):
    var value: FP
    var grad: FP
    var rows: Int
    var cols: Int
    var requires_grad: Bool
    var op: Int
    var start: Int
    var count: Int
    var saved: Args
    # The gradient buffer holds a value: written by a backward (or zeroed for
    # an unreached leaf), or caller storage from variable_into.
    var grad_ready: Bool
    # Produced in inference mode (no_grad): a value with no parents, no
    # gradient storage and no backward.
    var inferred: Bool
    # A LINEAR node's gradient buffer holds dL/d(pre-activation), not
    # dL/d(output): its activation derivative was already applied, by its
    # one consumer's dX epilogue or in place by its own backward.
    var grad_preact: Bool
    # The gradient buffer is caller storage (variable_into, custom_into,
    # binary_recorded with caller_grad): never re-pointed by a backward.
    var caller_grad: Bool
    # -1, or the first node of the alias group whose one gradient buffer
    # this node shares (custom_into_shared: a pass-through edge, the node's
    # gradient IS that input's gradient). Every member holds the same range.
    var alias_of: Int
    # The gradient buffer given at record time. `grad` differs from it only
    # while the node borrows a pass-through buffer (a reshape's or an add's
    # gradient, or backward_from's seed: AUTOGRAD_GRAD_ALIAS); each backward
    # starts by returning to it.
    var own_grad: FP


trait BackwardRules:
    # Native extensions receive one distinct destination per input, zeroed
    # unless zeroed_destination says the rule needs no zeros there. They
    # write VJPs there; the tape owns graph traversal and accumulation.
    # Return False for unknown tags so a backward refuses BEFORE touching grads.
    def supports(self, tag: Int) -> Bool:
        ...

    # True: zero-fill destination `edge` before apply (the safe default).
    # False: the rule overwrites every element of that destination, or never
    # touches it and the input needs no gradient, so the fill is skipped.
    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        ...

    # True: destination `edge` is the input's gradient buffer itself, never
    # scratch, and the tape adds nothing to it afterwards. The rule writes
    # that input's whole gradient there (or, for a graph whose rules share
    # the join, leaves it to the rule that does), including whatever other
    # consumers contributed. It is never zero-filled. A driver that records
    # a fixed graph uses it to run a fan-in or residual join inside the
    # kernel that already reads the operands, as a hand-written backward
    # does. False everywhere is the plain contract above.
    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        ...

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        ...

    # WHAT A RULE READS (lane w1009; the version counter, `Tape._vjp_needs`): whether the VJP of operation `tag` into
    # its input `edge` reads the VALUE of input k (k < 0: the operation's own output) as the forward left it,
    # through `inputs`, `output` or a buffer of an operand kept in `saved`. A backward after an in-place write of a
    # value is refused exactly when a rule on its way reads that value (PyTorch's rule: a node raises for what it
    # saved). THE DEFAULT, for a rule set that does not say: every input and the output, as a
    # torch.autograd.Function that saved them all: stricter than its reference where the reference saves less, and
    # never a gradient taken from changed words. A rule set that says less has read its kernels for it (the rank-N
    # elementwise, reduction, product and layout rules: autograd/rankn_fold.mojo, rankn_bmm.mojo, rankn_layout.mojo;
    # the import family's shape rules: autograd/import_api.mojo). A rule set that hands tags to another forwards the
    # question as it forwards `apply`. Asked once per value on a backward of a graph that was written in place;
    # never on any other backward (a default method of the trait: the Mojo API's generated structs use the form,
    # mojo_api/tests/trait_default_trial.mojo).
    # k = READS_KEPT_IDS (lane w1051) asks for the integer words at saved.p0: True where the rule reads a tensor's own
    # ids there (the segment reductions, the edge aggregation, lm_embedding, the head's targets). k = READS_KEPT_INDEX asks
    # for the index tensor whose address is at saved.p9 (scatter_add, gather, ScatterND, the edge gather).
    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        return True


@fieldwise_init
struct NoCustomRules(BackwardRules):
    def supports(self, tag: Int) -> Bool:
        return False

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return True

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        raise Error("custom backward rule not registered")


def _fill[E: Exec](mut ex: E, p: FP, n: Int, value: Float32 = 0) raises:
    var a = Args()
    a.p0 = p
    a.f0 = value
    ex.launch[OP_FILL](a, n)


def _copy[E: Exec](mut ex: E, dst: FP, src: FP, n: Int) raises:
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_COPY](a, n)


def _accumulate[E: Exec](mut ex: E, dst: FP, src: FP, n: Int) raises:
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_AG_ACCUMULATE](a, n)


#: autograd/wide_ops.mojo OP_WIDE_ACCUMULATE, restated (lane w1453): the tape launches the code and does not compile the
#: wide kernels' file, whose bodies the dispatch holds (sequence/dispatch.mojo: the range 7810 .. 7829)
comptime OP_WIDE_ACCUMULATE = 7826


def _accumulate_wide[E: Exec](mut ex: E, dst: FP, src: FP, words: Int) raises:
    """`_accumulate` for a WIDE gradient of `words` float32 words (lane w1453; autograd/wide_ops.mojo
    OP_WIDE_ACCUMULATE): words / 2 float64 numbers, each its own number read and written by one thread, the float64 add
    of core/d64_words.mojo (the binary64 unit, or on an Apple GPU the correctly rounded integer words: one result on
    every column). One launch, as the float32 form's."""
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_WIDE_ACCUMULATE](a, words // 2)


def _transpose[E: Exec](mut ex: E, dst: FP, src: FP, src_rows: Int, src_cols: Int,
                       preserve_words: Bool = False) raises:
    var a = Args()
    a.p0 = src
    a.p1 = dst
    a.i0 = src_rows
    a.i1 = src_cols
    a.i2 = Int(preserve_words)
    ex.launch[OP_AG_TRANSPOSE](a, src_rows * src_cols)


def _gemm_epi[E: Exec](
    mut ex: E, A: FP, Bm: FP, C: FP, M: Int, N: Int, K: Int,
    sam: Int, sak: Int, sbk: Int, sbn: Int, epi: Int, p3: FP, i10: Int, f0: Float32, f1: Float32,
    colsum_dst: FP = dummy_ptr(), colsum: Bool = False,
) raises:
    """A GEMM and its elementwise follower in one launch, with the argument
    layout of the MLP trainer's gemm_epi (sequence/mlp_fit.mojo). It
    launches OP_AGK_GEMM_EPI, op_gemm_epi's body, which DeviceExec runs on
    the tiled GEMM where OP_GEMM is tiled (lane ag-pass2-kernels): the hand
    path's words, the tiled kernel's loads. `colsum` (lane ag-pass3-impl,
    B dense) also writes colsum_dst[n] = column n of B summed / f1, the
    hand path's OP_COLSUM_DIV word (autograd/ops.mojo agk_colsum_args)."""
    var a = Args()
    a.p0 = A
    a.p1 = Bm
    a.p2 = C
    a.p3 = p3
    if colsum:
        if sbn != 1 or sbk != N:
            raise Error("autograd: the GEMM epilogue's column sums need a dense B")
        a.p4 = colsum_dst
        a.i11 = 1
    a.i0 = M
    a.i1 = N
    a.i2 = K
    a.i3 = sam
    a.i4 = sak
    a.i5 = sbk
    a.i6 = sbn
    a.i8 = N
    a.i9 = epi
    a.i10 = i10
    a.f0 = f0
    a.f1 = f1
    ex.launch[OP_AGK_GEMM_EPI](a, M * N)


def _linear_act(activation: Int) raises -> Int:
    """The MLP activation code of a linear node's activation."""
    if activation == 0:
        return ACT_IDENTITY
    if activation == SIGMOID:
        return ACT_LOGISTIC
    if activation == TANH:
        return ACT_TANH
    if activation == RELU:
        return ACT_RELU
    if activation == SOFTMAX:
        return ACT_SOFTMAX
    raise Error("linear takes activation 0 (none), RELU, SIGMOID, TANH or SOFTMAX")


def _gemm[E: Exec](
    mut ex: E, dst: FP, a: FP, b: FP, m: Int, n: Int, k: Int,
    ar: Int, ac: Int, br: Int, bc: Int,
) raises:
    var args = Args()
    args.p0 = a
    args.p1 = b
    args.p2 = dst
    args.i0 = m
    args.i1 = n
    args.i2 = k
    args.i3 = ar
    args.i4 = ac
    args.i5 = br
    args.i6 = bc
    args.i8 = n
    ex.launch[OP_GEMM](args, m * n)


def _fill_lazy_leaf[E: Exec](mut ex: E, n: _Node) raises:
    """The words of lazy leaf `n` (`Tape.lazy_leaf`) from its host elements: one upload, with the cast's launch when
    they are not float32 (int32) words already. A leaf of no element is refused: no operation reads one."""
    if n.rows * n.cols < 1:
        raise Error("ValueError: ops: a tensor of no element (a function's empty answer) is read with numpy, "
                    + "function_value or shape, or given to another function; a session operation takes at least one "
                    + "element")
    var src = CastIn(Int(n.saved.p0), n.saved.i1, n.saved.i2, n.rows, n.cols, n.cols * n.saved.i2, n.saved.i2)
    src.check("ops: a function's answer")
    if n.saved.i4 != 0:
        cast_resident(ex, n.value, src, n.saved.i3 != 0)  # lane w880: the elements are on the device already
    elif n.saved.i3 != 0:
        upload_cast_i32(ex, n.value, src, "ops: a function's integers")
    else:
        upload_cast(ex, n.value, src)


def _first_order_kind(op: Int) -> Bool:
    """A node kind below CUSTOM that the first-order backward differentiates."""
    return (op == LEAF or (op >= ADD and op <= DIVIDE) or (op >= RELU and op <= SCALE) or op == TRANSPOSE
            or op == RESHAPE or op == REDUCE or op == SOFTMAX or op == LOG_SOFTMAX or op == LOSS_ELEM
            or op == LOSS_CE or op == LOSS_SCE or op == LOSS_REDUCED or op == MATMUL or op == LINEAR
            or op == DROPOUT or op == EMBEDDING or op == EXPAND or op == CLAMP or op == PERMUTE_N)


@always_inline
def _passes_upstream(n: _Node, edge: Int, p: _Node) -> Bool:
    """True when binary node n's VJP into operand `edge` (node p) is n's
    upstream gradient itself: either operand of an add, or the left operand
    of a subtraction, at the output's shape (no broadcast)."""
    return (n.op == ADD or (n.op == SUBTRACT and edge == 0)) and p.rows == n.rows and p.cols == n.cols


struct Tape(Movable):
    """Record native FP32 tensor operations and compute first derivatives.

    Use the same executor for every operation on a tape. It owns tensor
    storage and must outlive the tape. reset() invalidates tensor handles
    and reuses storage for the next graph; release() also returns that
    storage to the executor. Operations are out of place.

    Example::

        var ex = HostExec()
        var tape = Tape()
        var x = tape.scalar(ex, 2.0, True)
        var loss = tape.multiply(ex, x, x)
        tape.backward(ex, loss)
        var dx = tape.gradients(ex, x)

    Inference: after no_grad() every operation computes its value exactly
    as when recording (the same kernels, so the same bits) but keeps no
    graph and no gradient storage; record() switches recording back on.
    Tensors made in inference mode are constants: backward from one, or
    gradient() of one, raises. Example::

        tape.no_grad()
        var y = tape.relu(ex, tape.matmul(ex, x, w))
        var prediction = tape.values(ex, y)
        tape.record()
    """
    var _nodes: List[_Node]
    var _parents: List[Int]
    var _buffers: List[FP]
    var _capacities: List[Int]
    var _cursor: Int
    var _identity: Optional[MutPointer[Int, MutUntrackedOrigin]]
    var _generation: Int
    var _recording: Bool
    # THE VERSION COUNTER (lane w998a, 2026-12-28; PyTorch's rule for in-place writes, torch 2.11.0 read for
    # behaviour). Both lists are EMPTY until the first in-place write of this graph (mark_mutated), so a graph that
    # is never written in place pays one length test a recorded node and one a backward, as the flag list they
    # replace did. From then on, one word per node each:
    #   _version[i]     how many in-place writes the storage node i reads took (the counter; a view, a reshape and
    #                   a detach share their base's storage, so one write moves each of them)
    #   _written_at[i]  len(_nodes) when that storage was last written (0: never)
    # WHAT A NODE SAVED is not stored: nodes are numbered in creation order, so node j recorded a value of node p
    # at the version p had when j was made, and that version differs from p's version now exactly when p's
    # storage was written after j was made: _written_at[p] > j. One compare per saved value at a backward, nothing
    # at record time. Which values a node's backward needs: `_vjp_needs`.
    var _version: List[Int]
    var _written_at: List[Int]
    # watch / assert_unchanged: node indices and their host value copies.
    var _watched: List[Int]
    var _snapshots: List[List[Float32]]
    # MOJOLEARN_AG_PROFILE set at construction: mark launches with the node
    # kind that issued them (sequence/launch_profile.mojo).
    var _profile: Bool
    # AUTOGRAD_CURVE_WORD (lane ag-pass6-fold): arm_fold_word's destination
    # and factor, armed until the next AXIS_ALL reduction takes them;
    # _word_node is the node whose fold wrote the word (-1: none yet).
    var _word_dst: FP
    var _word_factor: Float32
    var _word_armed: Bool
    var _word_node: Int
    # lane ag-embedding-op: the ids of this graph (Tape.ids), cleared by reset
    var _ids: List[_Ids]
    # lane ag-rankn-core: one rank-N shape per node, parallel to _nodes
    # (appended by _record, cleared by reset). The node's rows x cols is its
    # matrix view: rows = the product of the leading dims, cols = the last.
    var _shapes: List[ShapeN]
    # lane ag-ho-core (higher-order gradients, autograd/higher.mojo): the
    # node holding each node's gradient after the last recorded backward
    # (backward_recorded; -1: none), empty until one runs, cleared by
    # reset. grad_of reads it until the next recorded backward or reset.
    var _grad_node: List[Int]
    # The last backward was a recorded one: gradient() reads _grad_node.
    # Cleared by reset and by every first-order backward.
    var _recorded_live: Bool
    # A node of this graph keeps a copy of words another node holds (`copies_words`). Cleared by reset.
    var _copied: Bool
    # Lane w1059 (`keep_operand`): pairs (node y, node x), y's backward reads x's value though x is no input of y.
    # Cleared by reset; empty in a graph without a checkpointed segment or scan.
    var _kept_operands: List[Int]
    # Lane w1119: what the backward of a recorded Fourier transform is made of, the FFT family's numbers
    # (x_fft/fft_rule.mojo; the tape reads none of them: autograd/spectral_api.mojo writes them into its nodes). Given by
    # who records the first transform (autograd/function_rules.mojo `fn_rule_fft_words`), empty until then; reset() keeps
    # them, as they are the same for every graph.
    var fft_rule: List[Float32]
    # Lane w1131 (`take_unfilled`): new storage is taken without its fill of zeros. Kept across reset().
    var _unfilled: Bool
    # Lane w1200b (STEP_LAZY_GRADIENTS, the file's note above `comptime STEP_LAZY_GRADIENTS`): `_lazy`: a node recorded
    # now takes its gradient buffer in the backward; `_lazy_count`: how many nodes of this graph did (0 in every build
    # without the define: the backward then runs no statement of it). The four lists are one backward's: the slots
    # handed back, the holders of each slot, by node the slot its gradient lies in (-1: none of these; -2: handed
    # back), and the exchanges of slots to undo. Empty lists in a build without the define; cleared by reset.
    # Lane w1200b (KEEP_WORDS, the note at the file's head): this graph is recorded to be dropped before any backward
    # runs on it. Cleared by reset in a build with the kept words' define; never set in another.
    var _forward_only: Bool
    var _lazy: Bool
    var _lazy_count: Int
    var _lazy_last: Int
    var _lazy_pool: List[Int]
    var _lazy_refs: List[Int]
    var _lazy_owner: List[Int]
    var _lazy_swaps: List[Int]
    #: lane w1284: the lazy leaves over host elements that an operation has read: one upload each. Kept across reset()
    var leaf_uploads: Int
    #: lane w1453 (~/mojolearn-evidence/w1453/design.md): THE NODES WHOSE VALUE IS WIDE (autograd/wide.mojo: float64 numbers
    #: in this tape's float32 words, two a number), each once, in the order `mark_wide` was told of them. EMPTY for every
    #: graph but one that holds a float64 tensor. Its one reader is the backward's accumulation: a wide node's second and
    #: later contributions are added as float64 numbers (`_accumulate_wide`), where float32 words are added for every
    #: other node. Cleared by reset(); cut by `_rollback`.
    var _wide_nodes: List[Int]

    def __init__(out self):
        self._wide_nodes = List[Int]()
        self._nodes = List[_Node]()
        self._parents = List[Int]()
        self._buffers = List[FP]()
        self._capacities = List[Int]()
        self._cursor = 0
        self._identity = None
        self._generation = 0
        self._recording = True
        self._version = List[Int]()
        self._written_at = List[Int]()
        self._watched = List[Int]()
        self._snapshots = List[List[Float32]]()
        self._profile = launch_profile_level() > 0
        self._word_dst = dummy_ptr()
        self._word_factor = Float32(0)
        self._word_armed = False
        self._word_node = -1
        self._ids = List[_Ids]()
        self._shapes = List[ShapeN]()
        self._grad_node = List[Int]()
        self._recorded_live = False
        self._copied = False
        self._kept_operands = List[Int]()
        self.fft_rule = List[Float32]()
        self._unfilled = False
        self._forward_only = False
        self._lazy = False
        self._lazy_count = 0
        self._lazy_last = -1
        self._lazy_pool = List[Int]()
        self._lazy_refs = List[Int]()
        self._lazy_owner = List[Int]()
        self._lazy_swaps = List[Int]()
        self.leaf_uploads = 0

    def take_unfilled(mut self):
        """Say that every operation of this tape's graphs writes the whole of each buffer it takes before anything reads
        it, so that new storage needs no fill of zeros (a launch a buffer). The caller has read its operations for it:
        autograd/model.mojo `_layers_write_whole`. (A slot reused after reset() was never filled again.)"""
        self._unfilled = True

    def no_grad(mut self):
        """Enter inference mode: later operations keep no graph or gradients.

        Values are computed exactly as when recording. The mode lasts until
        record() and is kept across reset() and release().
        """
        self._recording = False

    def record(mut self):
        """Leave inference mode: later operations are recorded for backward."""
        self._recording = True

    def follows_writes(self) -> Bool:
        """Whether an in-place write of a tensor of this graph has anything to tell it: a recorded operation, whose
        backward may have saved the old words, or a view, a slice's piece or an expansion that keeps a copy of them (in
        inference mode too: `copies_words`). One length test and one flag. False after reset(), for a graph of leaves
        alone, and for an inference graph none of whose views was read densely, so that a decoding loop's writes walk
        nothing."""
        return len(self._parents) > 0 or self._copied

    def copies_words(mut self):
        """Say that a node of this graph keeps a copy of another node's words that PyTorch has as a view of them (a
        materialized view, a narrow, an expansion): `follows_writes`. One store beside the launch that copies."""
        self._copied = True

    def is_recording(self) -> Bool:
        """True unless no_grad() is in effect."""
        return self._recording

    def profile_mark(self, kind: Int, backward: Bool = True):
        """Attribute the launches since the last mark to node kind `kind`.

        Only has an effect when MOJOLEARN_AG_PROFILE is set (1 counts
        launches, 2 also times them). Forward operations mark themselves;
        a backward marks its launches as one row unless its node loop
        marks each node.
        """
        if not self._profile:
            return
        try:
            launch_profile_mark(PROFILE_BACKWARD if backward else PROFILE_FORWARD, kind)
        except:
            pass

    def _profile_phase(self, phase: Int):
        if not self._profile:
            return
        try:
            launch_profile_mark(phase, PROFILE_KIND_ALL)
        except:
            pass

    def profile_report(self) raises -> String:
        """The launch profile as text, when MOJOLEARN_AG_PROFILE is set.

        One line per operation code (launches, elements and, with
        MOJOLEARN_AG_PROFILE=2, milliseconds measured between
        synchronisations, a relative profile) and one line per forward or
        backward node kind. The table covers every executor and tape in
        the process since it was last cleared.
        """
        return ag_profile_report()

    def __deinit__(deinit self):
        # The tape keeps no executor reference, so it cannot free executor
        # storage here: call release(ex) when done. Anything not released is
        # reclaimed when the executor ends (it must outlive the tape).
        if self._identity:
            self._identity.value().unsafe_free()

    def release[E: Exec](mut self, mut ex: E) raises:
        """Return every buffer this tape allocated to the executor.

        Invalidates all tensor handles, like reset(). Caller-owned storage
        (variable, variable_into and the *_into outputs) is left alone. The
        tape can record again afterwards; it allocates fresh storage.
        """
        for i in range(len(self._buffers)):  # driver-loop: over tape storage slots
            ex.free(self._buffers[i])
        self._buffers.clear()
        self._capacities.clear()
        self.reset()

    def reset(mut self):
        """Discard the recorded graph and reuse its executor storage."""
        # launches since the last node (optimizer steps, losses) are "other"
        self._profile_phase(PROFILE_OTHER)
        self._nodes.clear()
        self._parents.clear()
        self._generation += 1
        self._cursor = 0
        self._version.clear()
        self._written_at.clear()
        self._watched.clear()
        self._snapshots.clear()
        self._word_armed = False
        self._word_node = -1
        self._ids.clear()
        self._shapes.clear()
        self._grad_node.clear()
        self._recorded_live = False
        self._copied = False
        self._kept_operands.clear()
        self._wide_nodes.clear()  # (lane w1453: empty for every graph but one that held a float64 tensor)
        comptime if STEP_LAZY_GRADIENTS:
            self._lazy = False
            self._lazy_count = 0
        comptime if KEEP_WORDS:
            self._forward_only = False

    def mark_wide(mut self, x: Tensor) raises:
        """Say that x's value is WIDE (autograd/wide.mojo: float64 numbers in this tape's float32 words, two a number, the
        last axis twice as long), so that a backward adds the contributions to its gradient as float64 numbers. The
        gradient of a wide value is wide: the same words' count, a float64 a number. Told once a tensor by who makes a
        float64 tensor (lane w1453: the session's float64 answers and casts); a tensor told twice is marked once. Once
        a float64 tensor; no other tensor pays anything."""
        var at = self._check(x)
        if (self._nodes[at].rows * self._nodes[at].cols) % 2 != 0:
            raise Error("ValueError: a wide value holds two words a number: this tensor holds an odd count of words")
        for k in range(len(self._wide_nodes)):  # small-loop(the graph's float64 tensors)
            if self._wide_nodes[k] == at:
                return
        self._wide_nodes.append(at)

    def is_wide(self, x: Tensor) raises -> Bool:
        """Whether x was marked wide (`mark_wide`). One length test for a graph without a float64 tensor."""
        if len(self._wide_nodes) == 0:
            return False
        var at = self._check(x)
        for k in range(len(self._wide_nodes)):  # small-loop(the graph's float64 tensors)
            if self._wide_nodes[k] == at:
                return True
        return False

    def wide_count(self) -> Int:
        """How many nodes of the graph are marked wide."""
        return len(self._wide_nodes)

    def forward_only(mut self):
        """Say that the graph recorded from here to the next reset is dropped before any backward runs on it (a
        checkpointed segment's first pass): an activation recorded on it makes no word for a backward to read
        (`keeps_words`). The step record's decision, STEP_RECOMPUTE, carried to the tape by who records such a graph.
        (Lane w1218: the store is compiled with the kept words' define alone, as its clearing in `reset` is: a build
        without it runs no statement here, and the checkpoint door's call costs nothing.)"""
        comptime if KEEP_WORDS:
            self._forward_only = True
        return

    @always_inline
    def keeps_words(self) -> Bool:
        """Whether an activation recorded now may store the word its backward would compute again (the note at the
        file's head): the graph is recorded for a backward of its own."""
        return not self._forward_only

    # ---- lane w1200b: gradient buffers taken by the backward (STEP_LAZY_GRADIENTS; the note at the file's head) ----
    @always_inline
    def _lazy_node(self, n: _Node) -> Bool:
        """Whether node n was recorded without a gradient buffer for the backward to take one: it requires a gradient,
        its gradient is not caller storage, and its own buffer is none (`_record` gives every other such node a slot)."""
        return n.requires_grad and not n.caller_grad and Int(n.own_grad) == Int(dummy_ptr())

    def _lazy_begin(mut self):
        """A backward of a graph with such nodes starts: nothing is held or handed back yet. Once a backward."""
        self._lazy_last = -1
        self._lazy_pool.clear()
        self._lazy_refs.clear()
        self._lazy_swaps.clear()
        self._lazy_owner.clear()
        for i in range(len(self._nodes)):  # driver-loop: over graph nodes, once a backward
            self._lazy_owner.append(-1)

    def _lazy_take[E: Exec](mut self, mut ex: E, node: Int, count: Int, mut start: Int) raises -> FP:
        """A buffer of `count` words for node `node`'s gradient, below the walk's scratch mark `start`: a slot handed
        back earlier in this walk, else a new slot at the cursor exchanged with the one at the mark, which moves up one.
        The scratch the current node took above the mark keeps its buffers. Once a first contribution of such a node."""
        var at = start
        var top = self._cursor
        if len(self._lazy_pool) > 0:
            at = self._lazy_pool.pop()
            # the slot's own growth rule (`_alloc`): its last holder's launches are queued, and a device keeps a freed
            # buffer until its queue drains
            self._cursor = at
            _ = self._alloc(ex, count)
            self._cursor = top
        else:
            _ = self._alloc(ex, count)
            if top != start:
                self._buffers.swap_elements(top, start)
                self._capacities.swap_elements(top, start)
                self._lazy_swaps.append(top)
                self._lazy_swaps.append(start)
            start += 1
        while len(self._lazy_refs) <= at:  # driver-loop: over the slots up to this one (once a new slot)
            self._lazy_refs.append(0)
        self._lazy_refs[at] = 1
        self._lazy_owner[node] = at
        return self._buffers[at]

    @always_inline
    def _lazy_lend(mut self, consumer: Int, operand: Int):
        """Node `operand` took node `consumer`'s gradient buffer as its own (a reshape's operand, a same-shape add's):
        one more holder of that buffer, where it is one this walk took."""
        var at = self._lazy_owner[consumer]
        self._lazy_owner[operand] = at
        if at >= 0:
            self._lazy_refs[at] += 1

    @always_inline
    def _lazy_release(mut self, node: Int):
        """Node `node`'s own backward has run: it holds its gradient buffer no more; the buffer's slot serves the next
        first contribution once its last holder let go."""
        var at = self._lazy_owner[node]
        if at >= 0:
            self._lazy_refs[at] -= 1
            if self._lazy_refs[at] == 0:
                self._lazy_pool.append(at)
            self._lazy_owner[node] = -2

    def _lazy_end(mut self):
        """The walk ended: every exchange of slots undone, last first, so each slot is where the walk found it."""
        var k = len(self._lazy_swaps) - 2
        while k >= 0:  # driver-loop: over the walk's slot exchanges, last first
            self._buffers.swap_elements(self._lazy_swaps[k], self._lazy_swaps[k + 1])
            self._capacities.swap_elements(self._lazy_swaps[k], self._lazy_swaps[k + 1])
            k -= 2
        self._lazy_swaps.clear()

    # ---- lane w1218: WHAT A TRAINING STEP'S MEMORY PLAN ASKS OF THE TAPE. autograd/program_step_record.mojo
    # `StepPlacement` read and wrote `_buffers`, `_capacities`, `_cursor`, `_nodes[i].value` and `_lazy` from outside
    # this file, and autograd/chain_api.mojo read `_word_armed`: each is one of these now. Every one inlines to the
    # field access it replaces (no call, no check added); none is called in a build without the plan's define but
    # `fold_word_armed`, which the chain's define alone reaches. ----
    @always_inline
    def slots_taken(self) -> Int:
        """How many storage slots the graph recorded so far holds: the position the next one takes."""
        return self._cursor

    @always_inline
    def slots_made(self) -> Int:
        """How many storage slots this tape has made in all (those in use, then those a reset left free)."""
        return len(self._buffers)

    @always_inline
    def slot_address(self, at: Int) -> Int:
        """The address of the buffer at slot position `at`."""
        return Int(self._buffers[at])

    @always_inline
    def nodes_recorded(self) -> Int:
        """How many nodes the current graph holds."""
        return len(self._nodes)

    @always_inline
    def node_value_address(self, index: Int) -> Int:
        """The address of the words node `index` records as its value."""
        return Int(self._nodes[index].value)

    @always_inline
    def forget_value(mut self, index: Int):
        """Node `index`'s words were handed back: it names no storage (the tape compares a destination with every
        recorded value's address: `_refuse_overlap`)."""
        self._nodes[index].value = dummy_ptr()

    @always_inline
    def exchange_slots(mut self, a: Int, b: Int):
        """The buffers (and their capacities) at slot positions `a` and `b` change places; no word moves."""
        self._buffers.swap_elements(a, b)
        self._capacities.swap_elements(a, b)

    @always_inline
    def give_back_last_slot(mut self):
        """The slot in use at the highest position is free: the next storage taken is that buffer."""
        self._cursor -= 1

    @always_inline
    def record_lazily(mut self, on: Bool):
        """Whether the nodes recorded from here take their gradient buffer in the backward (the note at the file's
        head, STEP_LAZY_GRADIENTS); read by `_record` in a build with the plan's define alone."""
        self._lazy = on

    @always_inline
    def fold_word_armed(self) -> Bool:
        """Whether `arm_fold_word` is waiting for the next AXIS_ALL reduction recorded on this tape."""
        return self._word_armed

    def arm_fold_word(mut self, dst: FP, factor: Float32):
        """AUTOGRAD_CURVE_WORD: the next AXIS_ALL sum or mean recorded on
        this tape also writes dst[0] = its output times `factor` (the word
        scale(output, factor) stores), from its own fold launch. Disarmed
        by that reduction, by disarm_fold_word or by reset."""
        self._word_dst = dst
        self._word_factor = factor
        self._word_armed = True
        self._word_node = -1

    def disarm_fold_word(mut self, x: Tensor) raises -> Bool:
        """Disarm arm_fold_word; True when x's own fold wrote the word (so
        the caller's scale and copy are not needed)."""
        var i = self._check(x)
        self._word_armed = False
        var wrote = self._word_node == i
        self._word_node = -1
        return wrote

    # ---- AUTOGRAD_TRANSPOSE_VIEW (lane ag-pass6-fold, PASS6 idea F(2)) ----
    # A transpose node records its value buffer without filling it
    # (saved.i9 = 1, saved.p0 the parent's buffer, saved.i0 / i1 the
    # parent's rows / cols). matmul reads the parent through GEMM strides
    # (the same words in the same k order); every other reader of the value
    # goes through _use or materialize, which launch the copy once. Values
    # are immutable while a graph lives (operations are out of place, and
    # a leaf must stay unchanged until backward finishes), so the copy made
    # later is the copy made at record time. value() refuses a pending view
    # (call materialize or value_of): no reader can see the unfilled buffer.
    #
    # Lane ag-rankn-core generalises the pending view (AUTOGRAD_RANKN.md 1.3):
    # a PERMUTE_N node, and a custom node of a rank-N tag (RN_TAG_FIRST ..
    # RN_TAG_END) recorded with Tape.strided_view_args (saved.i10 =
    # RN_VIEW_MARK), are pending strided views: saved.p0 the source, saved.i0
    # the base offset, saved.i1..i8 the strides, saved.p11 the descriptor.
    # A strided reader (operand_nd; matmul through GEMM strides when the
    # view's matrix view has two strides) reads them in place; a dense reader
    # fills the value buffer once with OP_RN_COPY_STRIDED (_fill_view). These
    # views are pending regardless of AUTOGRAD_TRANSPOSE_VIEW, which governs
    # the transpose node only; the TRANSPOSE branch is the code above.
    @always_inline
    def _pending(self, i: Int) -> Bool:
        if self._nodes[i].saved.i9 != 1:
            return False
        var op = self._nodes[i].op
        if op == PERMUTE_N:
            return True
        if op >= CUSTOM + RN_TAG_FIRST and op < CUSTOM + RN_TAG_END and self._nodes[i].saved.i10 == RN_VIEW_MARK:
            return True
        # (a LEAF whose saved.i9 is 1 is a lazy leaf, lane w878; every other leaf's saved words are 0, so it returned
        # at the first line)
        return op == TRANSPOSE or op == LEAF

    def _fill_view[E: Exec](self, mut ex: E, i: Int) raises:
        """Write pending view i's words into its value buffer (one copy
        launch; a lazy leaf: its one upload or cast); the caller clears or
        keeps the pending flag."""
        var n = self._nodes[i]
        if n.op == TRANSPOSE:
            _transpose(ex, n.value, n.saved.p0, n.saved.i0, n.saved.i1, True)
        elif n.op == LEAF:
            _fill_lazy_leaf(ex, n)
        elif self._slab_piece(n):
            # lane w1009: a split's or a slice's piece, whose operand was written in place: its slab read again from
            # the words it was read from, the exact words (`_slab_piece`: the view record inside its descriptor).
            # Reached from `written_in_place` alone: a piece is never pending
            rn_copy_strided(ex, n.value, n.saved.p0, n.saved.i0, n.saved.p11, RNL_REC_SHAPE, n.rows * n.cols, True)
        elif self._expansion(n):
            # lane w1040: an expansion of a written tensor, repeated again from its words (`written_in_place` alone)
            rn_copy_strided(ex, n.value, n.saved.p0, n.saved.i0, n.saved.p1, 0, n.rows * n.cols, True)
        else:
            rn_copy_strided(ex, n.value, n.saved.p0, n.saved.i0, n.saved.p11, 0, n.rows * n.cols, True)

    def _materialize_at[E: Exec](mut self, mut ex: E, i: Int) raises:
        if self._pending(i):
            self._fill_view(ex, i)
            if self._nodes[i].op == LEAF and self._nodes[i].saved.i4 == 0:  # lane w1284 (i4: its elements were on the device already)
                self.leaf_uploads += 1
            self._nodes[i].saved.i9 = 0
            if self._nodes[i].op != LEAF:
                self.copies_words()

    def _use[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Int:
        """_check, then materialize a pending view (its value is about to
        be read as a dense matrix)."""
        var i = self._check(x)
        self._materialize_at(ex, i)
        return i

    def materialize[E: Exec](mut self, mut ex: E, x: Tensor) raises:
        """Make x's value buffer hold its values (a transpose or permute
        recorded as a view is copied once; anything else is unchanged)."""
        _ = self._use(ex, x)

    def value_of[E: Exec](mut self, mut ex: E, x: Tensor) raises -> FP:
        """value(x) after materialize(ex, x)."""
        var i = self._use(ex, x)
        return self._nodes[i].value

    def _check(self, x: Tensor) raises -> Int:
        if not self._identity:
            raise Error("tensor belongs to an empty tape")
        if x._owner != Int(self._identity.value()) or x._generation != self._generation:
            raise Error("tensor belongs to another tape or an expired graph")
        if x._index < 0 or x._index >= len(self._nodes):
            raise Error("invalid tensor handle")
        return x._index

    def _alias_root(self, i: Int) -> Int:
        """The alias group of node i: its first member (i itself when it
        shares no gradient)."""
        var a = self._nodes[i].alias_of
        return i if a < 0 else a

    def _refuse_overlap(self, p: FP, n: Int, values: Bool, what: String, shared: Int = -1) raises:
        """Refuse caller storage [p, p + n) that overlaps a recorded
        tensor's gradient storage, or (values=True) its value storage.

        The ALIASING RULE (plan NATIVE_AUTOGRAD (git history)): between record
        and backward, storage the tape has seen is read-only except through
        tape operations. A host scan over the recorded nodes (graph
        structure, never data); inference mode records no gradients and
        skips it. `shared` >= 0 names an alias group (custom_into_shared):
        a member's gradient that is exactly [p, p + n) is the declared
        sharing and accepted; any other overlap is refused."""
        if not self._recording:
            return
        var a = Int(p)
        # lane w1223 (the plan is the default: CARE): whether this graph holds ANY node recorded without a gradient
        # buffer, read ONCE a call; a graph that holds none (every graph but a placed fit's step) asks no node
        var lazy_some = False
        comptime if STEP_LAZY_GRADIENTS:
            lazy_some = self._lazy_count > 0
        for i in range(len(self._nodes)):  # driver-loop: over graph nodes
            var node = self._nodes[i]
            var count = node.rows * node.cols
            # AUTOGRAD_GRAD_ALIAS: a node's own buffer, the one its next
            # backward writes; a borrowed range is its owner's (checked as
            # that node) or the caller's old seed (written by no backward)
            var g = Int(node.own_grad)
            comptime if STEP_LAZY_GRADIENTS:
                # lane w1200b: a node whose gradient the backward takes has no gradient storage to overlap yet (its
                # `own_grad` is `dummy_ptr()`, no range of the executor): the word one past the destination, which no
                # range that starts there overlaps; its value is still compared below
                if lazy_some and self._lazy_node(node):
                    g = a + n * 4
            if node.requires_grad and _ranges_overlap(a, n, g, count):
                if not (shared >= 0 and self._alias_root(i) == shared and g == a and count == n):
                    raise Error(what + " overlaps the gradient storage of a recorded tensor")
            if values and _ranges_overlap(a, n, Int(node.value), count):
                # lane w22-core (JM6 of wave23-core-causes-w23-jm, not settled by reading: SAGEConv backward refused in
                # Julia and MATLAB only, whose column-major x / grad_out the core copies): the ranges, so the next run
                # names which recorded value the destination meets (refusal path only)
                raise Error(what + " overlaps the value storage of a recorded tensor (destination [" + String(a) + ", +"
                    + String(n) + " floats) meets node " + String(i) + " of " + String(len(self._nodes)) + " (value ["
                    + String(Int(node.value)) + ", +" + String(count) + " floats), " + String(node.rows) + " x "
                    + String(node.cols) + ", requires_grad " + String(node.requires_grad) + ", own gradient at "
                    + String(g) + ")")

    def _refuse_seed_overlap(self, root: Int, seed: FP, accumulate: Bool) raises:
        """A backward seed may not overlap any recorded gradient, except
        the seed-in-place case: exactly the root's own gradient range
        (custom_into's grad_destination passed as the seed). An in-place
        seed cannot accumulate into a leaf root (it would add the buffer to
        itself)."""
        var a = Int(seed)
        var count = self._nodes[root].rows * self._nodes[root].cols
        var lazy_some = False  # lane w1223: as `_refuse_overlap`'s: read once a call
        comptime if STEP_LAZY_GRADIENTS:
            lazy_some = self._lazy_count > 0
        for i in range(len(self._nodes)):  # driver-loop: over graph nodes
            var node = self._nodes[i]
            if not node.requires_grad:
                continue
            # the buffer this backward writes (AUTOGRAD_GRAD_ALIAS: the
            # node's own; a range borrowed by an earlier backward is
            # returned before anything is written)
            var g = Int(node.own_grad)
            comptime if STEP_LAZY_GRADIENTS:
                if lazy_some and self._lazy_node(node):
                    continue  # lane w1200b: no gradient storage yet (`_refuse_overlap`'s note)
            if not _ranges_overlap(a, count, g, node.rows * node.cols):
                continue
            if i == root and g == a:
                if accumulate and node.op == LEAF:
                    raise Error("a seed held in the root's own gradient cannot accumulate into it")
                continue
            # a member of the root's alias group holds the root's gradient
            # range itself (custom_into_shared): the same seed in place
            if (g == a and node.rows * node.cols == count
                    and self._alias_root(i) == self._alias_root(root)):
                continue
            raise Error("backward seed overlaps the gradient storage of a recorded tensor")

    # ---- THE VERSION COUNTER (lane w998a; the fields' note at `_version`) ----
    @always_inline
    def _strided_view(self, n: _Node) -> Bool:
        """A node that reads another's words through strides (saved.p0 its source) and keeps a copy of its own once
        a dense reader asked for one: a transpose, a permutation, a rank-N view."""
        return (n.op == TRANSPOSE or n.op == PERMUTE_N
                or (n.op >= CUSTOM + RN_TAG_FIRST and n.op < CUSTOM + RN_TAG_END and n.saved.i10 == RN_VIEW_MARK))

    @always_inline
    def _slab_piece(self, n: _Node) -> Bool:
        """Lane w1009: a narrow (autograd/rankn_layout.mojo `rankn_narrow`: a split's or a slice's piece). The tape
        keeps it as a COPY of a slab of the words it was read from: saved.p0 those words, saved.i0 the slab's first
        word among them, and in its descriptor saved.p11, from word RNL_REC_SHAPE of record 0, the piece's shape and
        the strides it was read by, which is a view record (autograd/rankn.mojo RN_DESC_VIEW: the same words a
        permutation keeps at word 0). PyTorch has it as a VIEW of its operand, so an in-place write of a piece is the
        operand's, and a write of the operand is its pieces' (`written_in_place`). It is found by its own saved
        words, never by its parents: a session that does not record keeps no parents."""
        return n.op == CUSTOM + RN_NARROW and n.saved.i10 != RN_VIEW_MARK

    @always_inline
    def _expansion(self, n: _Node) -> Bool:
        """Lane w1040: an expand that repeats elements (autograd/import_api.mojo `imp_expand`), a COPY of its operand's
        words read at saved.p0 + saved.i0 through the view record saved.p1, whose strides are saved.i1 .. i8. PyTorch
        has it as a view with a stride of 0 along each repeated axis: written in place itself by a fill alone, a view of
        it that takes one element along each repeated axis by any write (`_carried`), and a write of its operand is its
        own (`written_in_place`)."""
        return n.op == CUSTOM + IMP_TAG_EXPAND

    def _view_record(self, at: Int, mut base: Int, mut strides: Array[Int, RN_MAX_RANK]):
        """Where view `at` (a transpose, a permutation, a rank-N view, a slice's piece or an expansion) reads its
        elements among its source's words saved.p0: element c at base + sum_k c_k strides[k]."""
        if self._nodes[at].op == TRANSPOSE:
            # (`operand_nd`: element (r, c) is the source's (c, r))
            base = 0
            strides = Array[Int, RN_MAX_RANK](fill=0)
            strides[0] = 1
            strides[1] = self._nodes[at].rows
            return
        base = self._nodes[at].saved.i0
        strides = self._view_strides(at)

    def _carried(
        self, chain: List[Int], links: Int, repeats: Int, mut base: Int, mut strides: Array[Int, RN_MAX_RANK]
    ) -> Bool:
        """Where view chain[0]'s elements lie among the words that view chain[links - 1] reads, each view of the chain
        a view of the next one: element c at base + sum_k c_k strides[k]. A step along an axis of chain[0] is a step
        along one axis of every view on the way, axes whose words follow one another taken as one (`rn_collapse`: a
        reshape that is a view may have joined them): found from the strides, row-major where the words are a view's own
        copy. False: two elements are one word (a step along an axis an expansion repeats) along an axis whose bit is
        not in `repeats`, or a step is along no axis. Shape metadata, at most 8 axes a view; reached for a write
        through an expansion and for a reshape of a view only."""
        var s = self._shapes[chain[0]]
        self._view_record(chain[0], base, strides)
        for link in range(1, links):  # driver-loop: over a chain of views
            var held = self._shapes[chain[link]]
            var inner_base = 0
            var inner = Array[Int, RN_MAX_RANK](fill=0)
            self._view_record(chain[link], inner_base, inner)
            var joined = List[Array[Int, RN_MAX_RANK]]()
            joined.append(inner.copy())
            rn_collapse(held, joined)
            for k in range(RN_MAX_RANK):  # small-loop(RN_MAX_RANK = 8: stride slots)
                inner[k] = joined[0][k]
            var own = held.strides()
            var place = Array[Int, RN_MAX_RANK](fill=0)
            var rest = base
            base = inner_base
            for k in range(held.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                place[k] = rest // own[k]
                rest -= place[k] * own[k]
                base += place[k] * inner[k]
            for a in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                if s.d[a] <= 1 or strides[a] == 0:
                    continue
                var k = 0
                while k < held.ndim and (held.d[k] <= 1 or strides[a] % own[k] != 0):
                    k += 1
                if k == held.ndim:
                    return False
                var step = strides[a] // own[k]
                place[k] += step * (s.d[a] - 1)
                if place[k] >= held.d[k]:
                    return False
                strides[a] = step * inner[k]
        for a in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            if s.d[a] > 1 and strides[a] == 0 and (repeats >> a) & 1 == 0:
                return False
        return True

    @always_inline
    def _reads_view(self, n: _Node) -> Bool:
        """Whether node n's words are a view's of another tensor (a transpose, a permutation, a rank-N view, a slice, an
        expansion), or n shares such a view's words: a reshape and a detach keep that in saved.i11, so no walk of the
        graph is made for it. False: the words are n's own, row-major."""
        if n.op == RESHAPE or n.op == LEAF:
            return n.saved.i11 != 0
        return self._strided_view(n) or self._slab_piece(n) or self._expansion(n)

    def _reshape_copies(self, i: Int, shape: ShapeN) -> Bool:
        """Whether PyTorch's `reshape` of node i, which reads a view's words (`_reads_view`), to `shape` is a copy: no
        strides over those words give the new shape. THE RULE IS TORCH'S FOR A VIEW: the axes whose words follow one
        another (or are one word) are taken as one, and each axis so made must be the product of new axes that follow
        one another. Shape metadata and one walk of the chain of views; for a reshape of a view only."""
        var chain = List[Int]()
        _ = self._write_chain(i, chain, _ANY_REPEATS)
        if len(chain) == 0:
            return False
        var base = 0
        var strides = Array[Int, RN_MAX_RANK](fill=0)
        if not self._carried(chain, len(chain), _ANY_REPEATS, base, strides):
            return True
        var held = self._shapes[chain[0]]
        var joined = List[Array[Int, RN_MAX_RANK]]()
        joined.append(strides.copy())
        rn_collapse(held, joined)
        var k = held.ndim - 1
        var left = held.d[k]
        for j in range(shape.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            var d = shape.d[shape.ndim - 1 - j]
            if d == 1:
                continue
            if left == 1 and k > 0:
                k -= 1
                left = held.d[k]
            if left % d != 0:
                return True
            left //= d
        return False

    def reshaped[E: Exec](mut self, mut ex: E, x: Tensor, shape: ShapeN) raises -> Tensor:
        """PyTorch's `reshape` and `flatten`: x's words in another shape (`view_nd`), or a copy of them, a tensor of its
        own with its own version, where x is a view and the new shape is none of its words (`_reshape_copies`: a
        transposed (3, 2) tensor or a (2, 3) expansion of one row to 6 elements). The gradient passes through unchanged
        either way. A tensor that is no view pays one test (`_reads_view`), which `view_nd` makes too."""
        var i = self._check(x)
        var over = self._reads_view(self._nodes[i])
        # THE INVARIANT `_shared` RESTS ON: it takes x's node from x._index and checks nothing. `_check` above returned
        # that index for this tape and this generation, and no statement between it and the call records or resets
        if not over or not self._reshape_copies(i, shape):
            return self._shared(ex, x, shape, over)
        rn_check(shape)
        # one strided copy, from the words the view reads: a view nothing has read densely is not filled for it
        # (`operand_nd`). The exact words: ids are subnormal patterns
        var src = self.operand_nd(ex, x)
        if shape.count() != src[2].count():
            raise Error("view_nd must preserve the element count")
        var words = List[Int]()
        rn_desc_view(words, src[2], src[3])
        var desc = self.descriptor(ex, words)
        var own = self._alloc(ex, shape.count())
        rn_copy_strided(ex, own, src[0], src[1], desc, 0, shape.count(), True)
        return self._record_nd(ex, own, shape, RESHAPE, [x], Args())

    def _holder(self, address: Int, below: Int) -> Int:
        """The first node before `below` whose value storage starts at `address` (-1: none): the node that made
        the storage a reshape or a detach shares."""
        for j in range(below):  # driver-loop: over graph nodes
            if Int(self._nodes[j].value) == address:
                return j
        return -1

    def _view_distinct(self, at: Int) -> Bool:
        """Whether every element of strided view `at` (a permutation or a rank-N view: its shape, and its source
        strides saved.i1 .. i8) reads a word of its own, so that a write through it is one word an element: the axes
        of more than one element taken from the smallest stride up, each stride larger than everything the smaller
        ones span (a permuted or sliced dense tensor always is; an expanded axis, stride 0, never). Shape metadata,
        at most 8 axes; by a write through such a view only."""
        var s = self._shapes[at]
        var strides = self._view_strides(at)
        var used = Array[Bool, RN_MAX_RANK](fill=False)
        var span = 0  # the largest offset the axes taken so far reach
        for _ in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            var pick = -1
            var least = 0
            for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                if used[k] or s.d[k] <= 1:
                    continue
                var size = strides[k] if strides[k] >= 0 else -strides[k]
                if pick < 0 or size < least:
                    pick = k
                    least = size
            if pick < 0:
                return True
            if least <= span:
                return False
            used[pick] = True
            span += least * (s.d[pick] - 1)
        return True

    def _write_chain(self, i: Int, mut chain: List[Int], repeats: Int = _NO_REPEATS) -> Bool:
        """The views an in-place write of node i's words goes through, nearest first: the node that made the words i
        reads when it is a transpose, a permutation or a rank-N view, then the tensor that one is a view of when it
        is a view too, and so on (lane w1009: a transpose alone was written through). False: some view on the way
        has elements that share a word (`_view_distinct`; through an expansion: `_carried`), which PyTorch refuses to
        write in place; along the axes `repeats` names they may. THE RULE IS OF THE WRITTEN REGION, node i's elements:
        a row or one element of an expanded tensor is written, the tensor itself is not."""
        var at = self._holder(Int(self._nodes[i].value), i + 1)
        while at >= 0:  # driver-loop: over a chain of views
            var n = self._nodes[at]
            if self._slab_piece(n):
                # a split's or a slice's piece: written through into the slab it was read from; the chain goes on
                # from the node that made those words (its operand, or what the operand is a view of)
                chain.append(at)
                at = self._holder(Int(n.saved.p0), at)
                continue
            if self._expansion(n):
                chain.append(at)
                var base = 0
                var strides = Array[Int, RN_MAX_RANK](fill=0)
                if not self._carried(chain, len(chain), repeats, base, strides):
                    return False
                at = self._holder(Int(n.saved.p0), at)
                continue
            if not self._strided_view(n):
                return True
            if n.op != TRANSPOSE and repeats != _ANY_REPEATS and not self._view_distinct(at):
                return False
            chain.append(at)
            at = self._holder(Int(n.saved.p0), at)
        return True

    def _bump(mut self, i: Int, chain: List[Int], first: Int = 0, own: Bool = True) -> List[Int]:
        """One in-place write of node i's storage: the version of every node that reads that storage moves (i, what
        shares its words, the tensors `chain` writes through, and every view of any of them), and each is stamped
        with the graph's length. The views that keep a copy of their own of the written words, for the caller to
        fill again: the views of `chain` before link `first`, whose copies the write went past, among them, and with
        `own` False node i's own. A host walk over the graph's nodes (structure, never data), once per write."""
        var stamp = len(self._nodes)
        while len(self._written_at) < stamp:  # driver-loop: over graph nodes (a graph's first write only)
            self._written_at.append(0)
            self._version.append(0)
        var bases = List[Int]()
        var counts = List[Int]()
        if own:
            bases.append(Int(self._nodes[i].value))
            counts.append(self._nodes[i].rows * self._nodes[i].cols)
        for c in range(first, len(chain)):  # driver-loop: over a chain of views
            var t = self._nodes[chain[c]]
            bases.append(Int(t.saved.p0))
            # (lane w1009) a transpose covers its source's words one for one. A permutation, a rank-N view or a
            # slice's piece may be a part of its source at an offset, so the written storage is taken as the WHOLE of
            # the tensor it is a view of: every node that reads any word of it moves, never fewer than were written
            var source = self._holder(Int(t.saved.p0), chain[c]) if t.op != TRANSPOSE else -1
            if source >= 0:
                counts.append(self._nodes[source].rows * self._nodes[source].cols)
            else:
                counts.append(t.rows * t.cols)
        var views = List[Int]()
        for j in range(stamp):  # driver-loop: over graph nodes, creation order (a view comes after its source)
            var n = self._nodes[j]
            var count = n.rows * n.cols
            var hit = False
            var through = False
            for r in range(len(bases)):  # driver-loop: over the written storages (one, and one per view met)
                if _ranges_overlap(Int(n.value), count, bases[r], counts[r]):
                    hit = True
                elif ((self._strided_view(n) or self._slab_piece(n) or self._expansion(n))
                        and _ranges_overlap(Int(n.saved.p0), 1, bases[r], counts[r])):
                    # (lane w1009: a split's or a slice's piece of a written tensor is filled again too, as a view is)
                    through = True
            if through and not hit:
                views.append(j)
                bases.append(Int(n.value))
                counts.append(count)
            if hit or through:
                self._written_at[j] = stamp
                self._version[j] += 1
        return views^

    def written_by_steps(mut self, leaves: List[Int], lengths: List[Int]) -> List[Int]:
        """Lane w1059: leaf node leaves[r]'s words were written in place (an optimizer's step) when this graph held
        lengths[r] nodes: the version of every node of that time that reads those words, or keeps a copy of them (a
        view's), moves, and each is stamped with that length, so that `_stale_find` answers what it would had the
        write been told at once. ONE walk over the graph's nodes for all the writes together (structure, never data),
        made by a session before the first operation, read-back or backward that follows a step of the same graph
        (autograd/ops_api.mojo `OpsSession._settle_steps`), never by the step. A node recorded after a write reads the
        new words and does not move by it. The views that keep a copy of the old words, in creation order, for
        `refresh_views` (audit w1059a)."""
        var count = len(self._nodes)
        while len(self._written_at) < count:  # driver-loop: over graph nodes (a graph's first write only)
            self._written_at.append(0)
            self._version.append(0)
        var bases = List[Int](capacity=len(leaves))
        var counts = List[Int](capacity=len(leaves))
        var stamps = lengths.copy()
        for r in range(len(leaves)):  # driver-loop: over the written parameters
            bases.append(Int(self._nodes[leaves[r]].value))
            counts.append(self._nodes[leaves[r]].rows * self._nodes[leaves[r]].cols)
        var views = List[Int]()
        for j in range(count):  # driver-loop: over graph nodes, creation order (a view comes after its source)
            var n = self._nodes[j]
            var words = n.rows * n.cols
            var copies = self._strided_view(n) or self._slab_piece(n) or self._expansion(n)
            for r in range(len(bases)):  # driver-loop: over the written storages (a parameter a step, and the views met)
                var length = stamps[r]
                if j >= length:
                    continue
                var hit = _ranges_overlap(Int(n.value), words, bases[r], counts[r])
                if not hit:
                    if not copies or not _ranges_overlap(Int(n.saved.p0), 1, bases[r], counts[r]):
                        continue
                    # a view with a copy of its own: what shares that copy or views it moves too. (The range above
                    # was taken before this append, so node j does not meet its own words.)
                    bases.append(Int(n.value))
                    counts.append(words)
                    stamps.append(length)
                    if len(views) == 0 or views[len(views) - 1] != j:  # (two steps of one parameter: one view)
                        views.append(j)
                self._written_at[j] = max(self._written_at[j], length)
                self._version[j] += 1
        return views^

    def refresh_views[E: Exec](mut self, mut ex: E, views: List[Int], live: List[Int]) raises:
        """Audit w1059a: `views` (`written_by_steps`: creation order) keep copies of words a step wrote, and PyTorch's
        view of a parameter reads the stepped words: the next read of each through one of the nodes `live` (those a
        handle of the session still names; no other node is read again) finds the new ones. A strided view that
        nothing else reads through is marked unread, as it was recorded, so its next dense reader fills it and no
        launch is made for one that is not read again; a copy that a reshape, a detach or another view reads through,
        a slice's piece and an expansion have no such mark and are filled now, one launch each, sources first. A copy
        no live node reads is left. Structure alone, over a few views; reached only when a step wrote a parameter
        some view of which holds a copy, and the graph was used again without a reset."""
        var direct = List[Bool](length=len(views), fill=False)
        var through = List[Bool](length=len(views), fill=False)
        for v in range(len(views) - 1, -1, -1):  # driver-loop: over the copies, a view before its source
            var at = Int(self._nodes[views[v]].value)
            var words = self._nodes[views[v]].rows * self._nodes[views[v]].cols
            for q in range(len(live)):  # driver-loop: over the live handles' nodes
                var i = live[q]
                if i == views[v]:
                    direct[v] = True
                elif self._pending(i):
                    # (a view nothing has read densely reads its source's words; a lazy leaf has none)
                    if self._nodes[i].op != LEAF and _ranges_overlap(Int(self._nodes[i].saved.p0), 1, at, words):
                        through[v] = True
                elif _ranges_overlap(Int(self._nodes[i].value), self._nodes[i].rows * self._nodes[i].cols, at, words):
                    through[v] = True
            for w in range(v + 1, len(views)):  # driver-loop: over the later copies
                if (direct[w] or through[w]) and _ranges_overlap(Int(self._nodes[views[w]].saved.p0), 1, at, words):
                    through[v] = True
        for v in range(len(views)):  # driver-loop: over the copies, a source before its views
            var i = views[v]
            if self._pending(i):
                continue  # (it holds no copy yet)
            if through[v] or (direct[v] and not self._strided_view(self._nodes[i])):
                self._fill_view(ex, i)
            elif direct[v]:
                self._nodes[i].saved.i9 = 1

    def _vjp_needs[R: BackwardRules](self, n: _Node, edge: Int, k: Int, rules: R) -> Bool:
        """Whether node n's VJP into its operand `edge` needs the value of its input k (k < 0: n's own output) as
        it was when n was recorded. The union of what PyTorch saves for the operation (torch 2.11.0, its
        derivative formulas read for behaviour: an addition saves nothing, a product the other operand, a quotient's
        divisor edge both operands, exp / sigmoid / tanh / sqrt / softmax / relu their result, log its input, a
        matrix product the other operand, a loss both of its arguments) and of what this tape's kernels read
        (`_backward`: a quotient's divisor edge reads the QUOTIENT, which torch does not save: it is needed here, or
        the gradient would be taken from changed words). Lane w1009: relu's VJP reads its RESULT, as PyTorch's
        (threshold_backward of the result: the launch is handed the node's own value where it was handed its
        input's, and relu(x) > 0 exactly where x > 0, so the gradient's words are the same), so a write of relu's
        input no longer refuses a backward through it. A CUSTOM node's rule says what it reads (`BackwardRules.reads`:
        the rank-N elementwise, reduction, product and layout rules exactly; a rule set that does not say reads
        every input and the output); a rank-N view's rule moves the upstream through strides and needs none."""
        var op = n.op
        if op >= CUSTOM:
            if self._strided_view(n):
                return False
            return rules.reads(op - CUSTOM, n.saved, edge, k)
        if (op == ADD or op == SUBTRACT or op == SCALE or op == TRANSPOSE or op == RESHAPE or op == PERMUTE_N
                or op == REDUCE or op == EXPAND or op == DROPOUT or op == EMBEDDING):
            return False
        if op == MULTIPLY or op == MATMUL:
            return k == 1 - edge
        if op == DIVIDE:
            return k == 1 if edge == 0 else True
        if op == LOG or op == CLAMP:
            return k == 0
        if (op == RELU or op == SIGMOID or op == TANH or op == EXP or op == SQRT or op == SOFTMAX
                or op == LOG_SOFTMAX):
            return k < 0
        if op == LINEAR:
            # (act' is read from the output; dX reads W; dW reads x, and W for its L2 term; db reads neither)
            if k < 0:
                return n.saved.i0 != ACT_IDENTITY
            if edge == 0:
                return k == 1
            if edge == 1:
                return k == 0 or (k == 1 and n.saved.f1 > 0)
            return False
        if op == LOSS_ELEM or op == LOSS_REDUCED or op == LOSS_CE or op == LOSS_SCE:
            return k == 0 or k == 1
        return True

    def _stale_find[R: BackwardRules](self, root: Int, rules: R, mut at: Int, mut which: Int) -> Bool:
        """THE VERSION CHECK: whether a backward from node `root` needs a value that was written in place after
        the node that needs it was recorded; then `at` is that node and `which` its input (-1: its own output;
        READS_KEPT_IDS: ids it saved; -2 - q: the kept operand at `_kept_operands[q + 1]`).
        One length test for a graph that was never written in place. Else one walk over the nodes the backward
        differentiates, one compare per value a node's VJP needs (`_vjp_needs`), before any gradient is touched.
        `rules`: the backward's own rules, which say what each custom node's rule reads (lane w1009)."""
        if len(self._written_at) == 0:
            return False
        var active = List[Bool]()
        var consumers = List[Int]()
        self._mark_active(root, active, consumers)
        for i in range(root + 1):  # driver-loop: over graph nodes
            if not active[i]:
                continue
            var n = self._nodes[i]
            if n.op == LEAF:
                continue
            for edge in range(n.count):  # driver-loop: over node inputs
                if not self._nodes[self._parents[n.start + edge]].requires_grad:
                    continue  # (no VJP runs into this operand, so nothing is needed for it)
                if self._written_at[i] != 0 and self._vjp_needs(n, edge, -1, rules):
                    at = i
                    which = -1
                    return True
                for k in range(n.count):  # driver-loop: over node inputs
                    if self._written_at[self._parents[n.start + k]] > i and self._vjp_needs(n, edge, k, rules):
                        at = i
                        which = k
                        return True
            if self._kept_ids(i, rules) >= 0:
                at = i
                which = READS_KEPT_IDS
                return True
        for q in range(0, len(self._kept_operands), 2):  # driver-loop: over the operands the graph's checkpoints keep
            var y = self._kept_operands[q]
            if y <= root and active[y] and self._written_at[self._kept_operands[q + 1]] > y:
                at = y
                which = -2 - q
                return True
        return False

    def keep_operand(mut self, y: Tensor, x: Tensor) raises:
        """Lane w1059: say that y's backward reads x's value though x is no input of y, because no gradient goes to x (a
        checkpointed segment runs again from every operand: its integer ids, a mask, a constant). A backward from y
        after an in-place write of x is refused as for an input the rule reads, by the same two words (`_written_at`
        and y's place in the graph). PyTorch's reentrant checkpoint saves every tensor it was given, whether it needs
        a gradient or not (torch/utils/checkpoint.py, `CheckpointFunction.forward`). Not an input with a flag: a
        custom node's backward reserves a gradient for each of its inputs, the ones that take none among them. Two
        integers once per recorded operand."""
        var at = self._check(y)
        self._kept_operands.append(at)
        self._kept_operands.append(self._check(x))

    def _kept_ids[R: BackwardRules](self, i: Int, rules: R) -> Int:
        """Lane w1051: the tensor of integer ids that node i saved and that was written in place after i was recorded, or
        -1: none was, i saved none, or they are a copy no tensor names (a host array of ids). PyTorch saves an
        embedding's and an index operation's indices with their version, as it saves a value. An EMBEDDING node
        (`index_select` among them) keeps the ids it reads at saved.p0 and the tensors an indexing made them from at
        saved.p1 .. p8 (`keep_index`); a custom node's rule says which of saved.p0 and p9 it keeps (`READS_KEPT_IDS`,
        `READS_KEPT_INDEX`). A view of the ids that keeps its own copy is a node of its own, whose version moves with
        its source's (`_bump`). Reached by a graph that was written in place only."""
        var n = self._nodes[i]
        var kept = List[Int]()
        if n.op == EMBEDDING:
            kept = [Int(n.saved.p0), Int(n.saved.p1), Int(n.saved.p2), Int(n.saved.p3), Int(n.saved.p4),
                    Int(n.saved.p5), Int(n.saved.p6), Int(n.saved.p7), Int(n.saved.p8)]
        elif n.op >= CUSTOM and not self._strided_view(n):
            if rules.reads(n.op - CUSTOM, n.saved, 0, READS_KEPT_IDS):
                kept.append(Int(n.saved.p0))
            if rules.reads(n.op - CUSTOM, n.saved, 0, READS_KEPT_INDEX):
                kept.append(Int(n.saved.p9))
        var none = Int(dummy_ptr())
        for q in range(len(kept)):  # small-loop(kept: at most nine index tensors of one node)
            if kept[q] == none:
                continue
            for j in range(i):  # driver-loop: over graph nodes
                if self._written_at[j] > i and _ranges_overlap(
                    Int(self._nodes[j].value), self._nodes[j].rows * self._nodes[j].cols, kept[q], 1
                ):
                    return j
        return -1

    def keep_index(mut self, y: Tensor, index: Tensor, which: Int = 0) raises:
        """Say that y's operation read its positions from `index` (the `which`-th index tensor, at most 8) through words
        it made itself, so that y's backward after an in-place write of `index` is refused as PyTorch's is, whose node
        saves the index. One address stored in y's own saved words, once a recorded operation; a y that no gradient
        passes through keeps nothing."""
        var at = self._check(y)
        if not self._nodes[at].requires_grad:
            return
        var words = self._nodes[self._check(index)].value
        if self._nodes[at].op != EMBEDDING:
            self._nodes[at].saved.p9 = words
        elif which == 0:
            self._nodes[at].saved.p1 = words
        elif which == 1:
            self._nodes[at].saved.p2 = words
        elif which == 2:
            self._nodes[at].saved.p3 = words
        elif which == 3:
            self._nodes[at].saved.p4 = words
        elif which == 4:
            self._nodes[at].saved.p5 = words
        elif which == 5:
            self._nodes[at].saved.p6 = words
        elif which == 6:
            self._nodes[at].saved.p7 = words
        else:
            self._nodes[at].saved.p8 = words

    def _refuse_stale(self, root: Int) raises:
        """`_refuse_stale_with` for a backward that has no custom rules (the recorded backward of
        autograd/higher.mojo, which differentiates no custom node)."""
        self._refuse_stale_with(root, NoCustomRules())

    def _refuse_stale_with[R: BackwardRules](self, root: Int, rules: R) raises:
        """Refuse a backward from node `root` that needs a value written in place since it was recorded
        (`_stale_find`), in PyTorch's words. `rules`: the backward's own (what each custom node's rule reads). A graph
        that was never written in place pays the one length test here, where the flag list's test stood, and no call."""
        if len(self._written_at) == 0:
            return
        var at = -1
        var which = -1
        if not self._stale_find(root, rules, at, which):
            return
        var p = at
        var said = String("the output")
        if which == READS_KEPT_IDS:
            p = self._kept_ids(at, rules)
            said = String("the integer ids")
        elif which >= 0:
            p = self._parents[self._nodes[at].start + which]
            said = String("input ") + String(which)
        elif which <= -2:
            p = self._kept_operands[-2 - which + 1]
            said = String("an operand that takes no gradient")
        raise Error(String(_VERSION_REFUSAL) + ": a tensor of " + String(self._nodes[p].rows) + " x "
            + String(self._nodes[p].cols) + " elements, " + said + " of an operation recorded before the write, is "
            + "at version " + String(self._version[p]) + "; record the graph again after the write")

    def stale(self, x: Tensor) raises -> Bool:
        """Whether a backward from x would be refused because a value it needs was written in place after the
        graph recorded it (mark_mutated). For a graph of the tape's own operations. Asked without a backward's rules, a
        custom node is taken to read every input and its output (`BackwardRules.reads`' default): a caller whose
        backward has rules asks `stale_with` with them, so that the answer is the one its backward gives."""
        var at = -1
        var which = -1
        return self._stale_find(self._check(x), NoCustomRules(), at, which)

    def stale_with[R: BackwardRules](self, x: Tensor, rules: R) raises -> Bool:
        """`stale` with the rules the backward from x would run with: exactly whether that backward would be refused
        (`_refuse_stale_with` asks `_stale_find` with the same rules). An ops session asks with its own
        (autograd/ops_api.mojo `OpsSession.stale`)."""
        var at = -1
        var which = -1
        return self._stale_find(self._check(x), rules, at, which)

    # (Removed, lane w1009: `is_leaf`, which lane w998a added for the Session's refusal "a leaf Variable that requires
    # grad is being used in an in-place operation": that is the message of PyTorch's in-place METHODS; an out= is
    # refused in the out='s own words whatever the written tensor is, autograd/ops_api.mojo `_function_lend_written`.)

    def version(self, x: Tensor) raises -> Int:
        """How many in-place writes x's storage took in this graph (PyTorch's `Tensor._version`)."""
        var i = self._check(x)
        return self._version[i] if i < len(self._version) else 0

    def mark_mutated(mut self, x: Tensor) raises:
        """Declare that x's storage was written in place: its version moves.

        The rule is PyTorch's version counter. A view, a reshape and a
        detach of x share its storage, so their version moves with it. A
        backward that needs a value saved before the write raises ("one of
        the variables needed for gradient computation has been modified by
        an inplace operation"); one that needs none of the written values
        runs: a backward through an addition of x runs, one through a
        product reads the other operand's saved value and raises when that
        operand was the one written. Tensors recorded afterwards read the
        new values and stay valid. reset() clears the counter.
        """
        var i = self._check(x)
        var chain = List[Int]()
        _ = self._write_chain(i, chain)
        _ = self._bump(i, chain)

    def refuse_view_write(self, x: Tensor, fills: Bool = False) raises:
        """Refuse, before anything is written, an in-place write of x that would go through a view several of whose
        elements are one word of the tensor it is a view of, in PyTorch's words (lane w1009: a write through a
        permutation or a sliced view is made, `written_in_place`; before, it was refused here). `fills`: the write
        gives every element one value, which no repeated word can hold two of: made, as torch's `fill_`."""
        var chain = List[Int]()
        var i = self._check(x)
        if not self._write_chain(i, chain, _ANY_REPEATS if fills else _NO_REPEATS):
            raise Error(_VIEW_WRITE_REFUSAL)

    def written_in_place[E: Exec](mut self, mut ex: E, x: Tensor, fills: Bool = False) raises:
        """x's own words were just written in place (a function wrote them where they lie). As PyTorch's in-place
        write of a tensor or of a view of one (a view is a base, an offset and strides, and the write is the base's):
        each view in the way hands the written words to the tensor it is a view of, nearest first: a transpose by the
        copy launch the tape has, a permutation and a rank-N (sliced) view by ONE STRIDED SCATTER (lane w1009:
        autograd/rankn_ops.mojo `rn_scatter_strided`, the view's own descriptor read the other way: element c of the
        view is written at base + sum_k c_k strides[k] of its source, one word an element, the words exact); a
        reshape, a flatten and a detach share the words already. Every other view that keeps a copy of the written
        words is filled again, so each handle reads the new values, and the BASE's version moves (mark_mutated: the
        counter is the storage's, so the base and every view of it move together). Nothing is recorded on the graph.
        Once per in-place write; a tensor that is no view and has none costs the walk of `_bump` alone."""
        var i = self._check(x)
        var chain = List[Int]()
        var repeats = _ANY_REPEATS if fills else _NO_REPEATS
        if not self._write_chain(i, chain, repeats):
            raise Error(_VIEW_WRITE_REFUSAL)
        self._hand_back(ex, i, chain, repeats)

    def _hand_back[E: Exec](mut self, mut ex: E, i: Int, chain: List[Int], repeats: Int) raises:
        """`written_in_place` once node i's words are written and `_write_chain` allowed it with `chain` and `repeats`.
        `_ROW_REPEATS`: only row 0 of i holds new words, and its rows are one row of the words below (an expanded
        table). `_ANY_REPEATS`: every element of i holds one value."""
        # Lane w1040, a view of an expansion (a slice of one that takes one element along each repeated axis): its words
        # go PAST the copies on the way, into the words the last expansion of the chain repeats, by one scatter at the
        # places the views' strides compose to (`_carried`); the copies, the expansion's with its other repetitions
        # among them, are then filled again as every other view of those words is
        var past = 0
        for c in range(len(chain)):  # driver-loop: over a chain of views (none for most tensors)
            if self._expansion(self._nodes[chain[c]]):
                past = c + 1
        if past > 0:
            var base = 0
            var strides = Array[Int, RN_MAX_RANK](fill=0)
            _ = self._carried(chain, past, repeats, base, strides)
            var s = self._shapes[chain[0]]
            for a in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                if strides[a] == 0:
                    s.d[a] = 1  # (an axis that repeats: its words once, from the first ones held, each word written once)
            var words = List[Int]()
            rn_desc_view(words, s, strides)
            var desc = self.descriptor(ex, words)
            rn_scatter_strided(ex, self._nodes[chain[past - 1]].saved.p0, self._nodes[chain[0]].value, base, desc, 0,
                               s.count())
        for c in range(past, len(chain)):  # driver-loop: over a chain of views (none for most tensors)
            var t = self._nodes[chain[c]]
            if self._slab_piece(t):
                # a split's or a slice's piece: its words back into the slab it was read from, through the strides it
                # was read by (`_slab_piece`: the view record inside its descriptor, the scatter every view takes)
                rn_scatter_strided(ex, t.saved.p0, t.value, t.saved.i0, t.saved.p11, RNL_REC_SHAPE, t.rows * t.cols)
                continue
            if t.op != TRANSPOSE:
                # (the view's dense words, which the function wrote or the view before it in the chain was just
                # handed, back through its strides: saved.p0 the source, saved.i0 the base offset, saved.p11 the
                # descriptor `_fill_view` reads the view by)
                rn_scatter_strided(ex, t.saved.p0, t.value, t.saved.i0, t.saved.p11, 0, t.rows * t.cols)
                continue
            # (t is (parent cols, parent rows): its words transposed back are its parent's, bit for bit)
            _transpose(ex, t.saved.p0, t.value, t.rows, t.cols, True)
        var views = self._bump(i, chain, max(past - 1, 0), repeats != _ROW_REPEATS)
        for v in range(len(views)):  # driver-loop: over the views that keep a copy of the written words
            if not self._pending(views[v]):
                self._fill_view(ex, views[v])

    def watch[E: Exec](mut self, mut ex: E, x: Tensor) raises:
        """Keep a host copy of x's value for a later assert_unchanged.

        A debugging aid: it downloads the value. Watching x again replaces
        the copy.
        """
        var i = self._use(ex, x)
        var copy = self.values(ex, x)
        for k in range(len(self._watched)):  # driver-loop: over watched tensors
            if self._watched[k] == i:
                self._snapshots[k] = copy^
                return
        self._watched.append(i)
        self._snapshots.append(copy^)

    def assert_unchanged[E: Exec](mut self, mut ex: E, x: Tensor) raises:
        """Raise if x's value differs, bit for bit, from its watch() copy.

        On a difference x is marked mutated (see mark_mutated) before the
        error is raised, so a later backward through its old consumers
        refuses. A debugging aid: it downloads the value.

        Example::

            var w = tape.variable(ex, weights, rows, cols)
            tape.watch(ex, w)
            # ... record, then before backward:
            tape.assert_unchanged(ex, w)
        """
        var i = self._use(ex, x)
        for k in range(len(self._watched)):  # driver-loop: over watched tensors
            if self._watched[k] != i:
                continue
            var before = self._snapshots[k].copy()
            var now = self.values(ex, x)
            if len(now) != len(before) or unsafe_memcmp(now.unsafe_ptr(), before.unsafe_ptr(), len(now)) != 0:
                self.mark_mutated(x)
                raise Error("tensor storage changed between record and backward")
            return
        raise Error("assert_unchanged needs an earlier watch() of this tensor")

    def _alloc[E: Exec](mut self, mut ex: E, n: Int) raises -> FP:
        var slot = self._cursor
        if slot == len(self._buffers):
            self._buffers.append(ex.alloc_unfilled(n) if self._unfilled else ex.alloc(n))
            self._capacities.append(n)
        elif self._capacities[slot] < n:
            # A slot is reused only by a later graph (after reset) or by the
            # next node's backward scratch, so nothing still names the old
            # buffer: return it (a device keeps it until its queue drains).
            # Doubling capacity bounds reallocations for growing shapes.
            var capacity = max(n, self._capacities[slot] * 2)
            ex.free(self._buffers[slot])
            self._buffers[slot] = ex.alloc_unfilled(capacity) if self._unfilled else ex.alloc(capacity)
            self._capacities[slot] = capacity
        self._cursor += 1
        return self._buffers[slot]

    def _shape(self, rows: Int, cols: Int) raises:
        if rows <= 0 or cols <= 0 or rows > ((1 << 60) // 4) // cols:
            raise Error("tensor dimensions must be positive and fit in addressable storage")

    def reserve[E: Exec](mut self, mut ex: E, elements: Int) raises -> FP:
        """Reserve executor storage for a custom operation until the next reset."""
        self._shape(1, elements)
        return self._alloc(ex, elements)

    def _record[E: Exec](
        mut self, mut ex: E, value: FP, rows: Int, cols: Int,
        op: Int, parents: List[Tensor], saved: Args, leaf_grad: Bool = False,
        grad_storage: FP = dummy_ptr(), caller_grad: Bool = False,
    ) raises -> Tensor:
        # ONE VALUE PATH (lane ag-forward). Every operation computes its value
        # (allocation through _alloc, or caller storage for *_into, then the
        # same launch helper) BEFORE calling _record, and _record never
        # launches a value kernel. Inference mode differs from recording only
        # here: the node keeps no parents, gets no gradient storage and is
        # marked inferred. So a recorded and a non-recorded forward run the
        # same kernels on the same inputs and produce the same bits by
        # construction. (Recording also takes gradient slots from _alloc, so
        # the two modes may place values in different slots; slot placement
        # never changes a value.)
        if self._profile:
            # the launches that computed this value (lane ag-pass2-kernels)
            self.profile_mark(op, False)
        self._shape(rows, cols)
        if not self._identity:
            self._identity = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(unsafe_alloc[Int](1)))
        if not self._recording:
            for p in parents:  # driver-loop: over node inputs
                _ = self._check(p)
            if len(self._written_at) > 0:  # (the version counter: a node made after a write starts unwritten)
                self._written_at.append(0)
                self._version.append(0)
            var at = len(self._nodes)
            self._nodes.append(_Node(value, dummy_ptr(), rows, cols, False, op, len(self._parents), 0,
                                     saved, False, True, False, False, -1, dummy_ptr()))
            self._shapes.append(ShapeN.matrix(rows, cols))
            return Tensor(Int(self._identity.value()), self._generation, at)
        var requires = leaf_grad
        var start = len(self._parents)
        for p in parents:
            var i = self._check(p)
            requires = requires or self._nodes[i].requires_grad
        for p in parents:
            self._parents.append(p._index)
        # No fill here: backward writes each gradient's first contribution
        # straight into it (see the invariant in _backward).
        var grad = dummy_ptr()
        var ready = False
        if requires:
            if caller_grad:
                grad = grad_storage
                ready = True
            else:
                comptime if STEP_LAZY_GRADIENTS:
                    # lane w1200b: no buffer now; the backward takes one at the node's first contribution
                    # (`_lazy_take`). A leaf keeps its own: the optimizer reads it after the backward.
                    if self._lazy and op != LEAF:
                        self._lazy_count += 1
                    else:
                        grad = self._alloc(ex, rows * cols)
                else:
                    grad = self._alloc(ex, rows * cols)
        if len(self._written_at) > 0:  # (the version counter: a node made after a write starts unwritten)
            self._written_at.append(0)
            self._version.append(0)
        var index = len(self._nodes)
        self._nodes.append(_Node(value, grad, rows, cols, requires, op, start, len(parents), saved, ready, False, False,
                                 requires and caller_grad, -1, grad))
        self._shapes.append(ShapeN.matrix(rows, cols))
        return Tensor(Int(self._identity.value()), self._generation, index)

    def variable[E: Exec](
        mut self, mut ex: E, data: FP, rows: Int, cols: Int, requires_grad: Bool = True,
    ) raises -> Tensor:
        """Record borrowed executor memory as a leaf; keep it unchanged until backward finishes."""
        return self._record(ex, data, rows, cols, LEAF, List[Tensor](), Args(), requires_grad)

    def variable_maybe_into[E: Exec](
        mut self, mut ex: E, data: FP, grad_destination: FP, rows: Int, cols: Int, wanted: Bool,
    ) raises -> Tensor:
        """`variable_into` where `wanted`, else `variable` without a gradient (`grad_destination` is then not read): the
        one record call either makes, with the choice as its arguments, so a batch loop that asks on some calls has no
        branch for it (lane w927a; autograd/model.mojo `_fit_batch_backward`). `grad_destination` is an allocation of
        its own, which overlaps no tensor of the graph: that is not asked here."""
        return self._record(ex, data, rows, cols, LEAF, List[Tensor](), Args(), wanted, grad_destination, wanted)

    def variable_into[E: Exec](
        mut self, mut ex: E, data: FP, grad_destination: FP, rows: Int, cols: Int,
    ) raises -> Tensor:
        """Record a differentiable leaf whose gradient lands in caller storage.

        `grad_destination` holds rows * cols floats of this executor. A
        backward writes the gradient there directly (accumulate=True adds to
        what it holds). Keep `data` unchanged until backward finishes, and
        do not let `grad_destination` overlap any tensor of the graph.
        """
        self._shape(rows, cols)
        var count = rows * cols
        self._refuse_overlap(grad_destination, count, True, "variable_into: grad_destination")
        self._refuse_overlap(data, count, False, "variable_into: data")
        if _ranges_overlap(Int(data), count, Int(grad_destination), count):
            raise Error("variable_into: grad_destination overlaps data")
        return self._record(ex, data, rows, cols, LEAF, List[Tensor](), Args(), True,
                            grad_destination, True)

    def tensor[E: Exec](
        mut self, mut ex: E, values: List[Float32], rows: Int, cols: Int,
        requires_grad: Bool = False,
    ) raises -> Tensor:
        """Copy a row-major host list onto the executor and record a leaf."""
        self._shape(rows, cols)
        if len(values) != rows * cols:
            raise Error("tensor data length does not match shape")
        var data = self._alloc(ex, rows * cols)
        ex.upload(data, FP(unsafe_from_address=Int(values.unsafe_ptr())), rows * cols)
        return self.variable(ex, data, rows, cols, requires_grad)

    def scalar[E: Exec](mut self, mut ex: E, value: Float32, requires_grad: Bool = False) raises -> Tensor:
        """Create a scalar on the executor."""
        var p = self._alloc(ex, 1)
        _fill(ex, p, 1, value)
        return self.variable(ex, p, 1, 1, requires_grad)

    # ---- the embedding op (lane ag-embedding-op, TAPE_EVERYWHERE path 4) ----
    # Tape.embedding gathers table rows by integer ids (an IdsHandle, the
    # tape's one non-float input) and records an EMBEDDING node whose VJP is
    # the embedding profile's run-sorted scatter-add into the table's
    # gradient (autograd/embedding_ops.mojo states the words). The VJP
    # writes the table's whole gradient itself: when that gradient already
    # holds a value (an accumulate=True leaf that holds one, or another
    # consumer's earlier contribution) the fold CONTINUES from it, as
    # Embedding.backward(ids, dy, grad=carry) does, instead of adding a
    # separately folded term; otherwise it starts from +0.0. So a tape
    # backward reproduces Embedding.backward's bits with and without a
    # carry, and microbatches in ascending position order reproduce the
    # unsplit gradient.
    def ids[E: Exec](mut self, mut ex: E, data: FP, n: Int) raises -> IdsHandle:
        """Record n integer row ids held in executor storage for embedding().

        `data` holds n int32 values, each as its bit pattern in one 4-byte
        word of this executor. The ids take no gradient. Keep the storage
        unchanged until backward finishes. The handle expires at reset().
        """
        if n < 1:
            raise Error("ids: at least one id is needed")
        self._refuse_overlap(data, n, False, "ids: data")
        if not self._identity:
            self._identity = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(unsafe_alloc[Int](1)))
        self._ids.append(_Ids(data, n, 0))
        return IdsHandle(Int(self._identity.value()), self._generation, len(self._ids) - 1)

    def _check_ids(self, h: IdsHandle) raises -> Int:
        if not self._identity:
            raise Error("ids belong to an empty tape")
        if h._owner != Int(self._identity.value()) or h._generation != self._generation:
            raise Error("ids belong to another tape or an expired graph")
        if h._index < 0 or h._index >= len(self._ids):
            raise Error("invalid ids handle")
        return h._index

    def ids_count(self, h: IdsHandle) raises -> Int:
        """The number of ids behind handle h."""
        return self._ids[self._check_ids(h)].n

    def embedding[E: Exec](
        mut self, mut ex: E, table: Tensor, ids: IdsHandle, padding_idx: Int = -1,
        plan: Int = AG_EMB_PLAN_AUTO, words: Bool = False, max_norm: Float32 = 0.0, norm_type: Float32 = 2.0,
        freq: Bool = False,
    ) raises -> Tensor:
        """Rows of `table` (vocab, width) picked by `ids`: an (n, width) tensor.

        Row t is table[ids[t]]. An id outside [0, vocab) is refused before
        any row is read. The table's gradient sums, for each row, the
        output gradient of every position that picked it, in ascending
        position order; row `padding_idx` (-1: none) gets a zero gradient.
        `plan` 0 (scan), 1 (sort) or 2 (auto) chooses how the backward
        groups positions by row; every plan gives the same bits. `words`:
        the table holds int32 words, copied as they are (a small integer's
        word is a subnormal float32 pattern, which the float gather zeroes).
        `max_norm` above 0: every picked row whose `norm_type`-norm exceeds
        it is first scaled, in the table itself, to max_norm / (norm + 1e-7)
        of itself, outside the gradient. `freq`: the gradient of a row is
        divided by the number of positions that picked it.

        Example::

            var w = tape.variable(ex, table, vocab, width)
            var x = tape.embedding(ex, w, tape.ids(ex, ids, n))
            tape.backward(ex, tape.sum(ex, x))
        """
        return self._embedding_to(ex, table, ids, padding_idx, plan, dummy_ptr(), False, words, max_norm, norm_type,
                                  freq)

    def embedding_into[E: Exec](
        mut self, mut ex: E, table: Tensor, ids: IdsHandle, output: FP, padding_idx: Int = -1,
        plan: Int = AG_EMB_PLAN_AUTO,
    ) raises -> Tensor:
        """embedding() written to caller storage of n * width floats.

        Keep `output` unchanged until backward finishes; it must not
        overlap a recorded tensor.
        """
        return self._embedding_to(ex, table, ids, padding_idx, plan, output, True)

    def _embedding_to[E: Exec](
        mut self, mut ex: E, table: Tensor, ids: IdsHandle, padding_idx: Int, plan: Int,
        into: FP, use_into: Bool, words: Bool = False, max_norm: Float32 = 0.0, norm_type: Float32 = 2.0,
        freq: Bool = False,
    ) raises -> Tensor:
        var w_at = self._use(ex, table)
        var w = self._nodes[w_at]
        var k = self._check_ids(ids)
        var rec = self._ids[k]
        var vocab = w.rows
        var width = w.cols
        var n = rec.n
        embedding_refuse_shape(n, vocab, width, padding_idx)
        _ = embedding_plan(plan, vocab, n)
        self._shape(n, width)
        if rec.checked == 0 or vocab < rec.checked:
            # every id against this table's rows, on the executor, before
            # the gather reads any (one read-back; a handle checked against
            # at most this many rows is not checked again)
            var cw = embedding_check_words(n)
            var scratch_a = self._alloc(ex, cw)
            var scratch_b = self._alloc(ex, cw)
            embedding_refuse_ids(ex, rec.data, n, vocab, scratch_a, scratch_b)
            self._ids[k].checked = vocab
        if use_into:
            self._refuse_overlap(into, n * width, True, "embedding_into: output")
        var output = into if use_into else self._alloc(ex, n * width)
        if max_norm > Float32(0.0):
            # torch.embedding_renorm_ of the picked rows, in place, before the gather. Lane w1040: it is an in-place write
            # as any other: the table's version moves whether a row was scaled or not, as torch's does (so a node
            # recorded before that saved the table's words is refused at its backward; the lookup below is recorded
            # after the write and is not), the tensor the table is a view of gets the words, and what repeats or slices
            # them reads the new ones. torch scales `weight[id]`, a view, row by row: a transposed or a sliced table is
            # rescaled through the view.
            var marks = self._alloc(ex, vocab + 1)
            var chain = List[Int]()
            var row = List[Int]()
            if self._write_chain(w_at, chain):
                embedding_renorm_into(ex, w.value, rec.data, n, vocab, width, max_norm, norm_type, marks)
                self._hand_back(ex, w_at, chain, _NO_REPEATS)
            elif (self._write_chain(w_at, row, _ROW_REPEATS) and self._shapes[w_at].ndim == 2
                    and self._shapes[w_at].same(self._shapes[row[0]])):
                # one row expanded to every row of the table: whichever row an id names, that one row is scaled, once
                # (its norm is then not above max_norm), and every row reads it
                var zero = self._alloc(ex, 1)
                _fill(ex, zero, 1)  # (the id 0: the same word as +0.0)
                embedding_renorm_into(ex, w.value, zero, 1, 1, width, max_norm, norm_type, marks)
                self._hand_back(ex, w_at, row, _ROW_REPEATS)
            else:
                # a row's own elements are one word: torch refuses to scale such a row, and has none to scale when no
                # picked row's norm is above max_norm. Which it is comes home, for such a table only
                var tried = self._alloc(ex, vocab * width)
                _copy(ex, tried, w.value, vocab * width)
                embedding_renorm_into(ex, tried, rec.data, n, vocab, width, max_norm, norm_type, marks)
                if self._words(ex, marks, vocab + 1)[vocab] != Float32(0.0):
                    raise Error(_VIEW_WRITE_REFUSAL)
        embedding_forward_into(ex, w.value, rec.data, output, n, width, words)
        var saved = Args()
        saved.p0 = rec.data
        saved.i0 = n
        saved.i1 = vocab
        saved.i2 = width
        saved.i3 = padding_idx
        saved.i4 = plan
        saved.i5 = 1 if freq else 0
        return self._record(ex, output, n, width, EMBEDDING, [table], saved)

    def value(self, x: Tensor) raises -> FP:
        """Return the executor pointer for a tensor's values."""
        var i = self._check(x)
        if self._pending(i):
            raise Error("autograd: the tensor is a view whose values are not copied yet: call materialize(ex, x) or value_of(ex, x)")
        return self._nodes[i].value

    def gradient(self, x: Tensor) raises -> FP:
        """Return the executor pointer for a differentiable tensor's gradient."""
        var at = self._check(x)
        var n = self._nodes[at]
        if n.inferred:
            raise Error(_INFERRED_REFUSAL)
        if not n.requires_grad:
            raise Error("tensor does not require a gradient")
        if self._recorded_live:
            # the last backward recorded its gradients (autograd/higher.mojo
            # backward_recorded): each one is a node, its value the gradient
            if at < len(self._grad_node) and self._grad_node[at] >= 0:
                return self._nodes[self._grad_node[at]].value
            if self.gradient_zeroed(x):  # (reached only where the read was refused before)
                return n.grad
            raise Error("tensor has no gradient: run backward from an output that depends on it")
        if not n.grad_ready:
            raise Error("tensor has no gradient: run backward from an output that depends on it")
        if n.grad_preact:
            raise Error("this linear output holds its pre-activation gradient: use preactivation_gradient")
        return n.grad

    def gradient_zeroed(self, x: Tensor) raises -> Bool:
        """Whether x is a leaf whose gradient a recorded backward made and `zero_gradient` then set to zeros: it has
        no gradient node any more and its own buffer holds the zeros (lane w933a: `gradient` refused it, where torch's
        .grad reads zeros after zero_grad(set_to_none=False)). `clear_gradient` leaves it not ready: False."""
        var at = self._check(x)
        return (self._recorded_live and at < len(self._grad_node) and self._grad_node[at] < 0
                and self._nodes[at].op == LEAF and self._nodes[at].requires_grad and self._nodes[at].grad_ready)

    def clear_gradient(mut self, x: Tensor) raises:
        """Forget a differentiable leaf's gradient: `gradient` refuses it
        until the next backward, and a backward with accumulate=True starts
        it from zero (its first contribution is written in place, the
        schedule of a leaf never written before). No launch."""
        var i = self._check(x)
        if self._nodes[i].op != LEAF:
            raise Error("clear_gradient takes a leaf tensor")
        if self._nodes[i].inferred or not self._nodes[i].requires_grad:
            return
        self._nodes[i].grad_ready = False
        if self._recorded_live and i < len(self._grad_node):
            self._grad_node[i] = -1

    def zero_gradient[E: Exec](mut self, mut ex: E, x: Tensor) raises:
        """Set a differentiable leaf's gradient to zeros (torch's zero_grad(set_to_none=False), lane w601):
        `gradient` reads the zeros and a backward that accumulates adds to them. One fill launch."""
        var i = self._check(x)
        if self._nodes[i].op != LEAF:
            raise Error("zero_gradient takes a leaf tensor")
        if self._nodes[i].inferred or not self._nodes[i].requires_grad:
            return
        self._nodes[i].grad = self._nodes[i].own_grad
        _fill(ex, self._nodes[i].own_grad, self._nodes[i].rows * self._nodes[i].cols)
        self._nodes[i].grad_ready = True
        self._nodes[i].grad_preact = False
        if self._recorded_live and i < len(self._grad_node):
            self._grad_node[i] = -1

    def preactivation_gradient(self, x: Tensor) raises -> FP:
        """Return the gradient with respect to a linear output's pre-activation.

        Available after a backward for an output recorded by linear or
        linear_into whose activation derivative was applied in place, and
        for one without an activation.
        """
        var n = self._nodes[self._check(x)]
        if n.op != LINEAR:
            raise Error("preactivation_gradient takes an output of linear or linear_into")
        if self._recorded_live:
            raise Error("preactivation_gradient is not kept by a backward with create_graph=True")
        if not n.requires_grad or not n.grad_ready:
            raise Error("tensor has no gradient: run backward from an output that depends on it")
        if not n.grad_preact and n.saved.i0 != ACT_IDENTITY:
            raise Error("the pre-activation gradient of this output was not kept")
        return n.grad

    def requires_grad(self, x: Tensor) raises -> Bool:
        """Return whether a backward computes a gradient for this tensor."""
        return self._nodes[self._check(x)].requires_grad

    # activation-ckpt begin: what a recomputing backward rule needs (autograd/nn_ckpt.mojo)
    def edges_hold_gradient(self, node: Int, root: Int) raises -> List[Bool]:
        """While a rule of custom node `node` runs inside the `_backward` from node `root`: for each input edge
        of `node`, whether that input's gradient already held a contribution when the traversal reached the node
        (the traversal's `touched` flag before the node's own edges). A rule that continues that gradient's fold
        (variable_carry with carry=True) reads it before it adds its own terms, so a recomputed segment's
        contributions land in the order the unrecomputed graph applies them.

        Derived from the graph here, by the rule that needs it: the traversal keeps nothing for it (lane
        fable-finalize: it stored one Bool per writes_total edge of EVERY graph, the transformer's and the
        Mambas' joins included). An input's gradient holds a contribution exactly when (1) it held one before
        the traversal (`grad_ready`, which the backward's setup leaves True only on a leaf accumulated into, and
        which the traversal does not change until it ends), or (2) a differentiated node above `node` (an
        ancestor of the root that needs a gradient, the `_mark_active` walk) takes it as an input: every such
        edge writes or adds a term when its node is visited, and nodes are visited in decreasing index. Host
        integers over the nodes above `node`, once per rule call."""
        if node < 0 or node >= len(self._nodes) or root < node or root >= len(self._nodes):
            raise Error("autograd: edges_hold_gradient: the node is not below the backward's root")
        var n = self._nodes[node]
        var held = List[Bool](capacity=n.count)
        for edge in range(n.count):  # driver-loop: over the node's inputs
            held.append(self._nodes[self._parents[n.start + edge]].grad_ready)
        var active = List[Bool](length=root + 1, fill=False)
        active[root] = True
        for reverse in range(root - node):  # driver-loop: over the graph nodes above `node`, reverse creation order
            var i = root - reverse
            if not active[i]:
                continue
            var m = self._nodes[i]
            for e in range(m.count):  # driver-loop: over node inputs
                var p = self._parents[m.start + e]
                if not self._nodes[p].requires_grad:
                    continue
                active[p] = True
                for edge in range(n.count):  # driver-loop: over the rule node's inputs
                    if self._parents[n.start + edge] == p:
                        held[edge] = True
        return held^

    def variable_carry[E: Exec](
        mut self, mut ex: E, data: FP, grad_destination: FP, shape: ShapeN, carry: Bool,
    ) raises -> Tensor:
        """A differentiable leaf over `data` (shape `shape`) whose gradient lands in caller storage, for a
        backward with accumulate=True: with `carry` the destination holds earlier contributions and every
        contribution of this graph is added to it in the tape's order; without, the first one is written in
        place, as for a leaf never written. A leaf that no output reaches must be released
        (release_leaf_gradient) before the backward, which would otherwise zero its destination."""
        rn_check(shape)
        var t = self._record(ex, data, shape.rows(), shape.cols(), LEAF, List[Tensor](), Args(), True,
                             grad_destination, True)
        self._nodes[t._index].grad_ready = carry
        return self._with_shape(t, shape)

    def release_leaf_gradient(mut self, x: Tensor) raises:
        """Make leaf `x` non-differentiable before a backward (a variable_carry leaf that no output of this
        graph reaches): the backward neither writes nor zero-fills its destination. The nodes recorded from it
        keep their flags; none of them is an ancestor of the output, so none is differentiated."""
        var i = self._check(x)
        if self._nodes[i].op != LEAF:
            raise Error("autograd: release_leaf_gradient takes a leaf")
        self._nodes[i].requires_grad = False

    def gradient_ready(self, x: Tensor) raises -> Bool:
        """Whether tensor `x`'s gradient buffer holds a value (after a backward, or a carried leaf)."""
        return self._nodes[self._check(x)].grad_ready

    def reaches(self, roots: List[Tensor], leaves: List[Tensor]) raises -> List[Bool]:
        """For each of `leaves`: whether a backward from `roots` (together) would differentiate it, i.e. it
        requires a gradient and is an ancestor of a differentiable root through differentiable nodes (the
        walk of `_mark_active` from several roots)."""
        var top = -1
        var active = List[Bool](length=len(self._nodes), fill=False)
        for r in range(len(roots)):  # driver-loop: over the roots (a segment's outputs)
            var i = self._check(roots[r])
            if self._nodes[i].requires_grad:
                active[i] = True
                if i > top:
                    top = i
        for reverse in range(top + 1):  # driver-loop: over graph nodes, reverse creation order
            var i = top - reverse
            if not active[i]:
                continue
            var n = self._nodes[i]
            for edge in range(n.count):  # driver-loop: over node inputs
                var p = self._parents[n.start + edge]
                if self._nodes[p].requires_grad:
                    active[p] = True
        var got = List[Bool](capacity=len(leaves))
        for j in range(len(leaves)):  # driver-loop: over the leaves asked about
            got.append(active[self._check(leaves[j])])
        return got^
    # activation-ckpt end

    def grad_of(self, x: Tensor) raises -> Tensor:
        """The gradient of x from the last recorded backward, as a tensor.

        After a backward that records its own computation
        (autograd.higher.backward_recorded), each gradient is a tensor of
        the graph: operations on it are recorded, and a later backward from
        a scalar built on it gives second derivatives. The handle stays
        valid until reset(); a later recorded backward makes new ones.
        """
        var at = self._check(x)
        var n = self._nodes[at]
        if n.inferred:
            raise Error(_INFERRED_REFUSAL)
        if not n.requires_grad:
            raise Error("tensor does not require a gradient")
        if len(self._grad_node) == 0:
            raise Error("no recorded gradient: call backward with create_graph=True first")
        if at >= len(self._grad_node) or self._grad_node[at] < 0:
            raise Error("tensor has no gradient: run backward from an output that depends on it")
        return self._handle(self._grad_node[at])

    # ---- lane ag-ho-core: helpers for autograd/higher.mojo ----
    def _handle(self, i: Int) raises -> Tensor:
        """The handle of node i of the current graph."""
        if not self._identity:
            raise Error("tensor belongs to an empty tape")
        return Tensor(Int(self._identity.value()), self._generation, i)

    def _rollback(mut self, nodes: Int, parents: Int, cursor: Int):
        """Drop the nodes recorded since len(_nodes) was `nodes` (a recorded
        backward that refused part way): their storage slots return to the
        cursor, nothing else of the graph changes."""
        while len(self._nodes) > nodes:  # driver-loop: over graph nodes
            _ = self._nodes.pop()
        while len(self._parents) > parents:  # driver-loop: over graph edges
            _ = self._parents.pop()
        while len(self._written_at) > nodes:  # driver-loop: over graph nodes
            _ = self._written_at.pop()
            _ = self._version.pop()
        if self._word_node >= nodes:
            self._word_node = -1
        # (lane w1453: a dropped node's wide mark goes with it. One length test where the graph holds no float64 tensor)
        if len(self._wide_nodes) > 0:
            var kept = List[Int]()
            for k in range(len(self._wide_nodes)):  # small-loop(the graph's float64 tensors)
                if self._wide_nodes[k] < nodes:
                    kept.append(self._wide_nodes[k])
            self._wide_nodes = kept^
        self._cursor = cursor

    def _mark_active(self, root: Int, mut active: List[Bool], mut consumers: List[Int]):
        """The ancestors of `root` that a backward differentiates (active)
        and the number of differentiated edges into each node (consumers).
        Shared by the first-order _backward and backward_recorded."""
        active = List[Bool](length=len(self._nodes), fill=False)
        consumers = List[Int](length=len(self._nodes), fill=0)
        active[root] = True
        # Creation order is topological. Mark only ancestors of this output;
        # disconnected invalid-domain operations are never differentiated.
        for reverse in range(root + 1):  # driver-loop: over graph nodes, reverse creation order
            var i = root - reverse
            if not active[i]:
                continue
            var n = self._nodes[i]
            for edge in range(n.count):  # driver-loop: over node inputs
                var p = self._parents[n.start + edge]
                if self._nodes[p].requires_grad:
                    active[p] = True
                    consumers[p] += 1

    def rows(self, x: Tensor) raises -> Int:
        return self._nodes[self._check(x)].rows

    def cols(self, x: Tensor) raises -> Int:
        return self._nodes[self._check(x)].cols

    # ---- rank-N shapes and views (lane ag-rankn-core, plan AUTOGRAD_RANKN (git history) 1.1-1.4) ----
    # Storage is one flat row-major buffer per tensor; the shape is metadata
    # (_shapes). rows(x) and cols(x) stay the matrix view. Nothing here
    # changes a word an existing operation writes: the existing methods only
    # gain metadata writes (_with_shape), and the new ones are new nodes.
    def shape_of(self, x: Tensor) raises -> ShapeN:
        """The shape of x (rank 2, (rows, cols), unless x was recorded with
        a rank-N shape or inherits one)."""
        return self._shapes[self._check(x)]

    def ndim(self, x: Tensor) raises -> Int:
        """The rank of x."""
        return self._shapes[self._check(x)].ndim

    def dim(self, x: Tensor, k: Int) raises -> Int:
        """The extent of axis k of x (negative k counts from the end)."""
        var s = self._shapes[self._check(x)]
        return s.d[rn_normalize_axis(k, s.ndim)]

    @always_inline
    def _with_shape(mut self, t: Tensor, shape: ShapeN) -> Tensor:
        """Set the rank-N shape of node t (its count equals rows * cols)."""
        self._shapes[t._index] = shape
        return t

    def _lead_shape(self, i: Int, cols: Int) -> ShapeN:
        """The shape of a row-wise result of node i with `cols` columns: i's
        leading dims and cols when i has rank 3 or more, else the matrix
        (rows of i, cols)."""
        var s = self._shapes[i]
        if s.ndim >= 3:
            return s.with_last(cols)
        return ShapeN.matrix(self._nodes[i].rows, cols)

    def _binary_shape(self, a_at: Int, b_at: Int, rows: Int, cols: Int) -> ShapeN:
        """The shape of an elementwise binary result over the matrix views:
        the operands' shape when they agree; the full operand's shape when
        the other is a (1, 1), (1, cols) or (rows, 1) broadcast of it (the
        trailing-dims broadcast); otherwise the matrix (rows, cols)."""
        var sa = self._shapes[a_at]
        var sb = self._shapes[b_at]
        if sa.same(sb):
            return sa
        var a_full = self._nodes[a_at].rows == rows and self._nodes[a_at].cols == cols
        var b_full = self._nodes[b_at].rows == rows and self._nodes[b_at].cols == cols
        if a_full and not b_full:
            return sa
        if b_full and not a_full:
            return sb
        return ShapeN.matrix(rows, cols)

    def _record_nd[E: Exec](
        mut self, mut ex: E, value: FP, shape: ShapeN,
        op: Int, parents: List[Tensor], saved: Args, leaf_grad: Bool = False,
        grad_storage: FP = dummy_ptr(), caller_grad: Bool = False,
    ) raises -> Tensor:
        """_record with a rank-N shape: the node's matrix view is
        (shape.rows(), shape.cols())."""
        rn_check(shape)
        var t = self._record(ex, value, shape.rows(), shape.cols(), op, parents, saved, leaf_grad,
                             grad_storage, caller_grad)
        return self._with_shape(t, shape)

    def variable_nd[E: Exec](
        mut self, mut ex: E, data: FP, shape: ShapeN, requires_grad: Bool = True,
    ) raises -> Tensor:
        """variable() with a shape of any rank up to 8: `data` holds
        shape.count() floats, row-major."""
        rn_check(shape)
        var t = self.variable(ex, data, shape.rows(), shape.cols(), requires_grad)
        return self._with_shape(t, shape)

    # lane w878 begin: A LEAF WHOSE WORDS ARE MADE AT ITS FIRST READ. A Session's function node keeps a function's
    # answer in the function's own width (autograd/function_node.mojo); the float32 or int32 words a tape operation
    # reads are made only when one does. It is one more pending node (AUTOGRAD_TRANSPOSE_VIEW above): every reader
    # already goes through `_use`, `materialize` or a strided read, so none pays a test for it.
    def lazy_leaf[E: Exec](
        mut self, mut ex: E, source: FP, kind: Int, item: Int, integers: Bool, shape: ShapeN, resident: Bool = False,
    ) raises -> Tensor:
        """A leaf (no gradient) of `shape` over shape.count() C-order host elements at `source` (core/cast_in.mojo's
        `kind`, `item` bytes each), whose tape words (float32, int32 bits when `integers`) are written once, at the
        first operation that reads them. The host elements must stay unchanged and alive until reset(). `resident`
        (lane w880): the elements are on the executor's device already, on its own context, so the read is the cast's
        launch alone.

        A shape with an axis of 0 is a tensor of no element (an empty answer): it has a shape and is given to no
        operation, whose read of it is refused in words."""
        var saved = Args()
        saved.p0 = source
        saved.i0 = _LAZY_LEAF_MARK
        saved.i1 = kind
        saved.i2 = item
        saved.i3 = 1 if integers else 0
        saved.i4 = 1 if resident else 0
        saved.i9 = 1
        if shape.count() < 1:
            var none = self._record(ex, dummy_ptr(), 1, 1, LEAF, List[Tensor](), saved)
            self._nodes[none._index].rows = shape.rows()
            self._nodes[none._index].cols = shape.cols()
            return self._with_shape(none, shape)
        rn_check(shape)
        var value = self._alloc(ex, shape.count())
        var t = self._record(ex, value, shape.rows(), shape.cols(), LEAF, List[Tensor](), saved)
        return self._with_shape(t, shape)

    def leaf_state(self, x: Tensor) -> Int:
        """LEAF_GONE when this tape no longer holds x's graph, LEAF_LAZY while no operation has read lazy leaf x,
        else LEAF_MADE. Never raises (Session.function_report's read)."""
        if not self._identity:
            return LEAF_GONE
        if x._owner != Int(self._identity.value()) or x._generation != self._generation:
            return LEAF_GONE
        if x._index < 0 or x._index >= len(self._nodes):
            return LEAF_GONE
        return LEAF_LAZY if self._pending(x._index) else LEAF_MADE
    # lane w878 end

    def variable_into_nd[E: Exec](
        mut self, mut ex: E, data: FP, grad_destination: FP, shape: ShapeN,
    ) raises -> Tensor:
        """variable_into() with a shape of any rank up to 8."""
        rn_check(shape)
        var t = self.variable_into(ex, data, grad_destination, shape.rows(), shape.cols())
        return self._with_shape(t, shape)

    def tensor_nd[E: Exec](
        mut self, mut ex: E, values: List[Float32], shape: ShapeN, requires_grad: Bool = False,
    ) raises -> Tensor:
        """tensor() with a shape of any rank up to 8: `values` holds
        shape.count() floats, row-major."""
        rn_check(shape)
        var t = self.tensor(ex, values, shape.rows(), shape.cols(), requires_grad)
        return self._with_shape(t, shape)

    def custom_nd[E: Exec](
        mut self, mut ex: E, inputs: List[Tensor], output: FP, shape: ShapeN, tag: Int, saved: Args,
    ) raises -> Tensor:
        """custom() with a shape of any rank up to 8 (the rule sees the
        matrix view rows x cols)."""
        rn_check(shape)
        var t = self.custom(ex, inputs, output, shape.rows(), shape.cols(), tag, saved)
        return self._with_shape(t, shape)

    def custom_into_nd[E: Exec](
        mut self, mut ex: E, inputs: List[Tensor], output: FP, grad_destination: FP, shape: ShapeN,
        tag: Int, saved: Args,
    ) raises -> Tensor:
        """custom_into() with a shape of any rank up to 8."""
        rn_check(shape)
        var t = self.custom_into(ex, inputs, output, grad_destination, shape.rows(), shape.cols(), tag, saved)
        return self._with_shape(t, shape)

    def descriptor[E: Exec](mut self, mut ex: E, words: List[Int]) raises -> FP:
        """Tape storage holding `words` as int32 bit patterns, one a word,
        until the next reset: the shapes and strides a rank-N kernel reads
        (bind it to Args.p11; read it with autograd.rankn.rn_word). One
        upload, never per element."""
        if len(words) < 1:
            raise Error("descriptor: at least one word is needed")
        var host = List[Float32](length=len(words), fill=Float32(0))
        for i in range(len(words)):  # small-loop(descriptor words: shape metadata, a few 17-word records, no data)
            var w = words[i]
            if w < -(1 << 31) or w >= (1 << 31):
                raise Error("descriptor: a shape or stride does not fit in 32 bits")
            host[i] = bitcast[DType.float32](Int32(w))
        var p = self._alloc(ex, len(words))
        ex.upload(p, FP(unsafe_from_address=Int(host.unsafe_ptr())), len(words))
        _ = len(host)  # keep-alive: Mojo frees a local at its last named use, which would be inside the upload's arguments
        return p

    def strided_view_args[E: Exec](
        mut self, mut ex: E, source: FP, base: Int, shape: ShapeN, strides: Array[Int, RN_MAX_RANK],
    ) raises -> Args:
        """The saved Args of a pending strided view (autograd.rankn
        RN_VIEW_MARK): element c of the view is source[base + sum_k c_k *
        strides[k]]. Record it with PERMUTE_N, or with custom_nd and a tag in
        RN_TAG_FIRST .. RN_TAG_END, and an output buffer of shape.count()
        floats that the tape fills at the first dense read."""
        rn_check(shape)
        var words = List[Int]()
        rn_desc_view(words, shape, strides)
        var a = Args()
        a.p0 = source
        a.p11 = self.descriptor(ex, words)
        a.i0 = base
        a.i1 = strides[0]
        a.i2 = strides[1]
        a.i3 = strides[2]
        a.i4 = strides[3]
        a.i5 = strides[4]
        a.i6 = strides[5]
        a.i7 = strides[6]
        a.i8 = strides[7]
        a.i9 = 1
        a.i10 = RN_VIEW_MARK
        return a

    def _view_strides(self, i: Int) -> Array[Int, RN_MAX_RANK]:
        """A pending strided view's strides (saved.i1 .. i8)."""
        var a = self._nodes[i].saved
        var st = Array[Int, RN_MAX_RANK](fill=0)
        st[0] = a.i1
        st[1] = a.i2
        st[2] = a.i3
        st[3] = a.i4
        st[4] = a.i5
        st[5] = a.i6
        st[6] = a.i7
        st[7] = a.i8
        return st^

    def operand_nd[E: Exec](
        mut self, mut ex: E, x: Tensor,
    ) raises -> Tuple[FP, Int, ShapeN, Array[Int, RN_MAX_RANK]]:
        """x as a strided read, without a copy: (buffer, base offset, shape,
        element strides). Element c of x is buffer[base + sum_k c_k *
        strides[k]]. A dense tensor is (its values, 0, its shape, row-major
        strides); a pending view is its source read through the view's
        strides; a lazy leaf's words are made here, once."""
        var i = self._check(x)
        var s = self._shapes[i]
        var zero: Int = 0
        if self._pending(i):
            if self._nodes[i].op == TRANSPOSE:
                # element (r, c) is the source's (c, r): strides (1, rows)
                var st = Array[Int, RN_MAX_RANK](fill=0)
                st[0] = 1
                st[1] = self._nodes[i].rows
                return (self._nodes[i].saved.p0, zero, s, st^)
            if self._nodes[i].op == LEAF:
                # lane w878: its source is not float32 words, so no stride reads it
                self._materialize_at(ex, i)
                return (self._nodes[i].value, zero, s, s.strides())
            return (self._nodes[i].saved.p0, self._nodes[i].saved.i0, s, self._view_strides(i))
        return (self._nodes[i].value, zero, s, s.strides())

    def _gemm_view(self, i: Int) -> Tuple[Bool, Int, Int]:
        """Whether node i's matrix view reads as a GEMM operand in place:
        (True, row stride, column stride) for a dense node, a pending
        transpose, or a pending strided view at base 0 whose leading axes
        collapse to one stride; else (False, 0, 0) and the caller
        materializes it first."""
        var zero: Int = 0
        var one: Int = 1
        if not self._pending(i):
            return (True, self._nodes[i].cols, one)
        if self._nodes[i].op == TRANSPOSE:
            return (True, one, self._nodes[i].rows)
        if self._nodes[i].saved.i0 != 0:
            return (False, zero, zero)
        var s = self._shapes[i]
        var st = self._view_strides(i)
        if s.ndim < 1:
            return (True, zero, zero)
        var lead_d = Array[Int, RN_MAX_RANK](fill=1)
        var lead_s = Array[Int, RN_MAX_RANK](fill=0)
        for k in range(s.ndim - 1):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            lead_d[k] = s.d[k]
            lead_s[k] = st[k]
        var lead = ShapeN(s.ndim - 1, lead_d^)
        var ls = List[Array[Int, RN_MAX_RANK]]()
        ls.append(lead_s^)
        rn_collapse(lead, ls)
        if lead.ndim != 1:
            return (False, zero, zero)
        return (True, ls[0][0], st[s.ndim - 1])

    def view_nd[E: Exec](mut self, mut ex: E, x: Tensor, shape: ShapeN) raises -> Tensor:
        """x's elements, row-major, in a new shape with the same element
        count (reshape, flatten, squeeze, unsqueeze). No copy: the result
        shares x's storage, and its gradient passes through unchanged. A
        pending view is copied once first."""
        # (x is checked once, by `_use`, as before the version counter; `_reads_view` reads the node's operation and
        # two saved words, which filling a pending view does not change)
        rn_check(shape)
        var n_at = self._use(ex, x)
        # (read before the call: an argument that reads the tape is not formed inside a call that takes it `mut`)
        var over = self._reads_view(self._nodes[n_at])
        return self._shared_at(ex, x, n_at, shape, over)

    def _shared[E: Exec](mut self, mut ex: E, x: Tensor, shape: ShapeN, over: Bool) raises -> Tensor:
        """`view_nd` of a tensor its caller has checked already (`reshaped`: x's node is x._index); `over`: x reads a
        view's words (`_reads_view`), and so does the result."""
        rn_check(shape)
        self._materialize_at(ex, x._index)
        return self._shared_at(ex, x, x._index, shape, over)

    @always_inline
    def _shared_at[E: Exec](mut self, mut ex: E, x: Tensor, n_at: Int, shape: ShapeN, over: Bool) raises -> Tensor:
        """The one body of `view_nd` and `_shared`: x's checked node n_at, its pending view filled, in `shape`."""
        var n = self._nodes[n_at]
        if shape.count() != n.rows * n.cols:
            raise Error("view_nd must preserve the element count")
        var saved = Args()
        saved.i11 = Int(over)
        return self._record_nd(ex, n.value, shape, RESHAPE, [x], saved)

    def permute[E: Exec](mut self, mut ex: E, x: Tensor, axes: List[Int]) raises -> Tensor:
        """x with its axes reordered: axis j of the result is axis axes[j]
        of x (negative axes count from the end; every axis once).

        No copy at record time: the result is a view read in place by
        strided readers (matmul when its matrix view has two strides, and
        the rank-N operations); any other reader copies it once. Its
        gradient is the upstream gradient permuted back.

        Example::

            var x = tape.tensor_nd(ex, data, ShapeN.of([2, 3, 4]), True)
            var y = tape.permute(ex, x, [0, 2, 1])   # (2, 4, 3)
        """
        var xi = self._check(x)
        var s = self._shapes[xi]
        if len(axes) != s.ndim:
            raise Error("permute: axes must name every axis of the tensor once")
        var perm = Array[Int, RN_MAX_RANK](fill=0)
        var seen = Array[Bool, RN_MAX_RANK](fill=False)
        var identity = True
        for j in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            var k = rn_normalize_axis(axes[j], s.ndim)
            if seen[k]:
                raise Error("permute: axes must name every axis of the tensor once")
            seen[k] = True
            perm[j] = k
            if k != j:
                identity = False
        if identity:
            return self.view_nd(ex, x, s)
        # the source as x is read (a view of a view composes its strides)
        var src = self.operand_nd(ex, x)
        var src_strides = src[3].copy()
        var od = Array[Int, RN_MAX_RANK](fill=1)
        var fs = Array[Int, RN_MAX_RANK](fill=0)
        for j in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            od[j] = s.d[perm[j]]
            fs[j] = src_strides[perm[j]]
        var o = ShapeN(s.ndim, od^)
        var saved = self.strided_view_args(ex, src[0], src[1], o, fs)
        # VJP record (saved.p1): x's gradient (dense, x's shape) element c
        # reads the upstream (dense, o's shape) at sum_k c_k * so[inv[k]],
        # inv[perm[j]] = j
        var so = o.strides()
        var vs = Array[Int, RN_MAX_RANK](fill=0)
        for j in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            vs[perm[j]] = so[j]
        var vjp_words = List[Int]()
        rn_desc_view(vjp_words, s, vs)
        saved.p1 = self.descriptor(ex, vjp_words)
        var output = self._alloc(ex, o.count())
        return self._record_nd(ex, output, o, PERMUTE_N, [x], saved)

    def values[E: Exec](self, mut ex: E, x: Tensor) raises -> List[Float32]:
        """Download a tensor into a row-major host list."""
        var vi = self._check(x)
        var n = self._nodes[vi]
        if self._pending(vi):
            # a pending view: fill its buffer (the flag stays; a later
            # materialize copies the same words again)
            self._fill_view(ex, vi)
        return self._words(ex, n.value, n.rows * n.cols)

    def _words[E: Exec](self, mut ex: E, p: FP, count: Int) raises -> List[Float32]:
        """`count` words of the executor's storage from p, downloaded."""
        var result = List[Float32](length=count, fill=0)
        ex.download(FP(unsafe_from_address=Int(result.unsafe_ptr())), p, len(result))
        return result^

    def gradients[E: Exec](self, mut ex: E, x: Tensor) raises -> List[Float32]:
        """Download a differentiable tensor's gradient into a host list."""
        var p = self.gradient(x)
        var n = self._nodes[self._check(x)]
        return self._words(ex, p, n.rows * n.cols)

    def _binary[E: Exec](mut self, mut ex: E, x: Tensor, y: Tensor, op: Int) raises -> Tensor:
        return self._binary_to(ex, x, y, op, dummy_ptr(), False)

    def binary_into[E: Exec](mut self, mut ex: E, x: Tensor, y: Tensor, op: Int, output: FP) raises -> Tensor:
        """add/subtract/multiply/divide (op ADD, SUBTRACT, MULTIPLY or DIVIDE
        from autograd.ops) written to caller storage of the broadcast shape.

        Values equal the matching method's. Keep `output` unchanged until
        backward finishes; it must not overlap an input.
        """
        if op != ADD and op != SUBTRACT and op != MULTIPLY and op != DIVIDE:
            raise Error("binary_into takes ADD, SUBTRACT, MULTIPLY or DIVIDE")
        return self._binary_to(ex, x, y, op, output, True)

    def _binary_to[E: Exec](
        mut self, mut ex: E, x: Tensor, y: Tensor, op: Int, into: FP, use_into: Bool,
    ) raises -> Tensor:
        var a_at = self._use(ex, x)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, y)
        var b = self._nodes[b_at]
        if (a.rows != b.rows and a.rows != 1 and b.rows != 1) or (a.cols != b.cols and a.cols != 1 and b.cols != 1):
            raise Error("incompatible tensor shapes for broadcasting")
        var rows = max(a.rows, b.rows)
        var cols = max(a.cols, b.cols)
        self._shape(rows, cols)
        if use_into:
            self._refuse_overlap(into, rows * cols, True, "binary_into: output")
        var output = into if use_into else self._alloc(ex, rows * cols)
        # Every other slot keeps the Args() placeholder; the body touches
        # p0, p1 and p2 only. x * x binds its one buffer once (i10 = 1).
        var args = Args()
        args.i1 = op
        args.i2 = rows
        args.i3 = cols
        args.i4 = a.rows
        args.i5 = a.cols
        args.i6 = b.rows
        args.i7 = b.cols
        args.p0 = a.value
        if Int(b.value) == Int(a.value):
            args.i10 = 1
        else:
            args.p1 = b.value
        args.p2 = output
        ex.launch[OP_AG_BIN_FWD](args, rows * cols)
        var shape = self._binary_shape(a_at, b_at, rows, cols)  # rank-N metadata only
        var t = self._record(ex, output, rows, cols, op, [x, y], args)
        return self._with_shape(t, shape)

    def add[E: Exec](mut self, mut ex: E, x: Tensor, y: Tensor) raises -> Tensor:
        """Add tensors with scalar, row, or column broadcasting."""
        return self._binary(ex, x, y, ADD)

    def subtract[E: Exec](mut self, mut ex: E, x: Tensor, y: Tensor) raises -> Tensor:
        return self._binary(ex, x, y, SUBTRACT)

    def multiply[E: Exec](mut self, mut ex: E, x: Tensor, y: Tensor) raises -> Tensor:
        return self._binary(ex, x, y, MULTIPLY)

    def divide[E: Exec](mut self, mut ex: E, x: Tensor, y: Tensor) raises -> Tensor:
        return self._binary(ex, x, y, DIVIDE)

    def _unary[E: Exec](mut self, mut ex: E, x: Tensor, op: Int, scale: Float32 = 1) raises -> Tensor:
        return self._unary_to(ex, x, op, scale, dummy_ptr(), False)

    def unary_into[E: Exec](
        mut self, mut ex: E, x: Tensor, op: Int, output: FP, scale: Float32 = 1,
    ) raises -> Tensor:
        """An elementwise or row operation written to caller storage.

        op is RELU, SIGMOID, TANH, EXP, LOG, SQRT, SCALE (factor `scale`),
        SOFTMAX or LOG_SOFTMAX from autograd.ops. `output` holds x's
        rows * cols floats; values equal the matching method's. Keep it
        unchanged until backward finishes; it must not overlap x.
        """
        if (op < RELU or op > SCALE) and op != SOFTMAX and op != LOG_SOFTMAX:
            raise Error("unary_into takes an elementwise or softmax operation")
        return self._unary_to(ex, x, op, scale, output, True)

    def _unary_to[E: Exec](
        mut self, mut ex: E, x: Tensor, op: Int, scale: Float32, into: FP, use_into: Bool,
    ) raises -> Tensor:
        var n_at = self._use(ex, x)
        var n = self._nodes[n_at]
        if use_into:
            self._refuse_overlap(into, n.rows * n.cols, True, "unary_into: output")
        var output = into if use_into else self._alloc(ex, n.rows * n.cols)
        var a = Args()
        a.p0 = n.value
        a.p1 = output
        if op == SOFTMAX or op == LOG_SOFTMAX:
            a.i0 = 1 if op == LOG_SOFTMAX else 0
            a.i1 = n.cols
            ex.launch[OP_AG_SOFTMAX_FWD](a, n.rows)
        else:
            a.i0 = op
            a.f0 = scale
            ex.launch[OP_AG_UNARY_FWD](a, n.rows * n.cols)
        var shape = self._shapes[n_at]  # rank-N metadata only: the input's shape
        var t = self._record(ex, output, n.rows, n.cols, op, [x], a)
        return self._with_shape(t, shape)

    def relu[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        return self._unary(ex, x, RELU)

    def sigmoid[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        return self._unary(ex, x, SIGMOID)

    def tanh[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        return self._unary(ex, x, TANH)

    def exp[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        return self._unary(ex, x, EXP)

    def log[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        return self._unary(ex, x, LOG)

    def sqrt[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        return self._unary(ex, x, SQRT)

    def scale[E: Exec](mut self, mut ex: E, x: Tensor, factor: Float32) raises -> Tensor:
        return self._unary(ex, x, SCALE, factor)

    def softmax[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        """Normalize each row with a numerically stable softmax."""
        return self._unary(ex, x, SOFTMAX)

    def log_softmax[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        return self._unary(ex, x, LOG_SOFTMAX)

    def dropout[E: Exec](
        mut self, mut ex: E, x: Tensor, p: Float32, seed: UInt64, counter: Int,
    ) raises -> Tensor:
        """Zero each element with probability p and scale the rest by 1 / (1 - p).

        The mask is a pure function of (seed, counter, element index), so the
        same seed and counter give the same mask on every executor and every
        run. Use a new counter for every training step (for example the step
        number) and the same one when a step is replayed. 0 <= p < 1 and
        0 <= counter < 2^63.

        Example::

            var h = tape.relu(ex, tape.matmul(ex, x, w))
            var d = tape.dropout(ex, h, 0.1, seed, step)
        """
        if not (p >= Float32(0) and p < Float32(1)):
            raise Error("dropout probability must be in [0, 1)")
        if counter < 0:
            raise Error("dropout counter must be in [0, 2^63)")
        var n_at = self._use(ex, x)
        var n = self._nodes[n_at]
        var output = self._alloc(ex, n.rows * n.cols)
        # s = 1 / (1 - p) once here in float32; every element then takes one
        # rounded multiply by s (autograd/data_ops.mojo).
        var scale = identical_div(Float32(1), Float32(1) - p)
        var a = dropout_args(seed, counter, p, scale)
        a.p0 = n.value
        a.p1 = output
        ex.launch[OP_AG_DROPOUT_FWD](a, n.rows * n.cols)
        var shape = self._shapes[n_at]  # rank-N metadata only: the input's shape
        var t = self._record(ex, output, n.rows, n.cols, DROPOUT, [x], dropout_args(seed, counter, p, scale))
        return self._with_shape(t, shape)

    def matmul[E: Exec](mut self, mut ex: E, x: Tensor, y: Tensor) raises -> Tensor:
        """Multiply two matrices using the existing native GEMM executor.

        x may have any rank: its leading axes are rows of the product, and
        the result keeps them."""
        var xi = self._check(x)
        var yi = self._check(y)
        # lane ag-rankn-core: a pending rank-N view whose matrix view needs
        # more than two strides (or a base offset) is copied once here; a
        # dense operand or a pending transpose is untouched (no new launch on
        # any existing call)
        if not self._gemm_view(xi)[0]:
            self._materialize_at(ex, xi)
        if not self._gemm_view(yi)[0]:
            self._materialize_at(ex, yi)
        var shape = self._lead_shape(xi, self._nodes[yi].cols)  # rank-N metadata only
        var a = self._nodes[xi]
        var b = self._nodes[yi]
        if a.cols != b.rows:
            raise Error("matmul inner dimensions differ")
        self._shape(a.rows, b.cols)
        var output = self._alloc(ex, a.rows * b.cols)
        # each operand dense or a transpose view read through its strides
        # (the GEMM folds the same words in the same k order either
        # way); the backward reads the same buffers and strides (saved)
        var l = self._operand(xi)
        var r = self._operand(yi)
        _gemm(ex, output, l[0], r[0], a.rows, b.cols, a.cols, l[1], l[2], r[1], r[2])
        var saved = Args()
        saved.p0 = l[0]
        saved.p1 = r[0]
        saved.i0 = l[3]
        saved.i1 = r[3]
        saved.i2 = l[1]
        saved.i3 = l[2]
        saved.i4 = r[1]
        saved.i5 = r[2]
        saved.i6 = 1
        var t = self._record(ex, output, a.rows, b.cols, MATMUL, [x, y], saved)
        return self._with_shape(t, shape)

    def linear[E: Exec](
        mut self, mut ex: E, x: Tensor, weight: Tensor, bias: Optional[Tensor] = None,
        activation: Int = 0, l2: Float32 = 0, divisor: Float32 = 0, weight_out_in: Bool = False,
    ) raises -> Tensor:
        """A dense layer, activation(x @ weight + bias), recorded as one node.

        Use it for dense layers instead of matmul, add and an activation:
        it runs one forward launch and three backward launches per layer.

        Args:
            x: The (rows, inputs) input.
            weight: The (inputs, outputs) weights ((outputs, inputs) with
                weight_out_in).
            bias: An optional (1, outputs) bias.
            activation: 0 (none), RELU, SIGMOID, TANH or SOFTMAX from
                autograd.ops.
            l2: L2 penalty on the weights; needs a positive `divisor`.
            divisor: When positive, this layer's weight gradient is
                (x^T dZ + l2 * weight) / divisor and its bias gradient is
                the column sum of dZ divided by `divisor` (dZ the gradient
                with respect to the pre-activation). 0 leaves both unscaled.
            weight_out_in: The weight is (outputs, inputs), torch's
                F.linear layout: the result is x @ weight^T + bias, the
                GEMM reading the weight through its strides (no copy, the
                same k order and words as a dense (inputs, outputs) weight),
                and the weight's gradient is dZ^T x, (outputs, inputs).
                Not with l2 or divisor (lane w601, Session.linear).

        Returns:
            The (rows, outputs) activated output.

        Example::

            var h = tape.linear(ex, x, w1, b1, RELU)
            var logits = tape.linear(ex, h, w2, b2)
        """
        return self._linear_to(ex, x, weight, bias, activation, l2, divisor, dummy_ptr(), False, weight_out_in)

    def linear_into[E: Exec](
        mut self, mut ex: E, x: Tensor, weight: Tensor, bias: Optional[Tensor], activation: Int,
        output: FP, l2: Float32 = 0, divisor: Float32 = 0,
    ) raises -> Tensor:
        """linear() with its output written to caller storage.

        `output` holds rows * outputs floats of this executor and must not
        overlap x. Keep it unchanged until backward finishes. Record
        `weight` and `bias` with variable_into to have their gradients land
        in caller storage as well.
        """
        return self._linear_to(ex, x, weight, bias, activation, l2, divisor, output, True, False)

    def _linear_to[E: Exec](
        mut self, mut ex: E, x: Tensor, weight: Tensor, bias: Optional[Tensor], activation: Int,
        l2: Float32, divisor: Float32, into: FP, use_into: Bool, weight_out_in: Bool,
    ) raises -> Tensor:
        # LAUNCHES PER DENSE LAYER (lane ag-fusion2, read from the code).
        # Hand-assembled MLP (sequence/mlp_fit.mojo, AUTOGRAD_MLP_OFF, deleted 2026-10-19):
        #   forward 1 (gemm_epi EPI_BIAS_ACT; + OP_SOFTMAX for a softmax
        #   output); backward 3: gemm_epi EPI_L2GRAD (dW), OP_COLSUM_DIV
        #   (db), gemm_epi EPI_ACT_BWD (dX times the layer below's act');
        #   2 for the first layer (no dX).
        # Unfused tape (matmul + add + activation): forward 3 (2 without an
        #   activation); backward activation VJP 1, the product's add VJP 1,
        #   the bias's add VJP 3 (elementwise VJP + two-launch blocked fold),
        #   GEMMs 2 (1 for the first layer), the MLP's L2GRAD + DIVS export
        #   2: 9 (8 for the first layer); plus 1 seed copy a backward.
        # This node: forward 1 (gemm_epi EPI_BIAS_ACT, the hand path's call;
        #   + OP_SOFTMAX for softmax; without a bias OP_GEMM + OP_ACT).
        #   Backward 3: dW = gemm_epi EPI_L2GRAD (OP_GEMM when unscaled),
        #   db = OP_COLSUM_DIV (OP_COLSUM when unscaled), dX = gemm_epi
        #   EPI_ACT_BWD with the input layer's activation derivative in the
        #   epilogue when the input is a linear node consumed only here
        #   (else OP_GEMM). 2 for a layer whose input needs no gradient.
        #   The dZ materialisation launch (OP_ACT_BWD in place, or the
        #   softmax VJP into scratch) runs only when no consumer fused the
        #   activation derivative and the seed is not the pre-activation
        #   gradient (backward_from_preactivation): 0 in the MLP. With
        #   backward_from_preactivation the root needs no seed copy either.
        #   So the MLP runs exactly the hand path's launches with the hand
        #   path's arguments.
        # Lane ag-pass3-impl (AUTOGRAD_PASS3_DB, default on): with a bias, a
        #   divisor and both parameter gradients wanted, db comes out of the
        #   dW launch (the tile's column-sum epilogue on NVIDIA/AMD; one
        #   OP_COLSUM_DIV after the GEMM elsewhere): backward 2 a layer on the
        #   tile (1 for the first layer), the hand path's db words.
        var a_at = self._use(ex, x)
        var a = self._nodes[a_at]
        var w_at = self._use(ex, weight)
        var w = self._nodes[w_at]
        # lane w601: torch's (outputs, inputs) weight is B(k, n) = W[n * inputs + k], read through
        # the GEMM's strides (no copy, the dense form's k order and words); resolved once per call
        var w_in = w.cols if weight_out_in else w.rows
        if a.cols != w_in:
            if weight_out_in:
                raise Error("linear: input columns must equal weight columns (the weight is (outputs, inputs))")
            raise Error("linear: input columns must equal weight rows")
        var act = _linear_act(activation)
        if divisor < 0 or (l2 != 0 and not (divisor > 0)):
            raise Error("linear: divisor must be positive when l2 is set, and never negative")
        if weight_out_in and (l2 != 0 or divisor != 0):
            raise Error("linear: l2 and divisor take the (inputs, outputs) weight layout")
        var rows = a.rows
        var cols = w.rows if weight_out_in else w.cols
        var inner = a.cols
        # the weight's B strides: (cols, 1) dense (inputs, outputs); (1, inner) for (outputs, inputs)
        var wbk = 1 if weight_out_in else cols
        var wbn = inner if weight_out_in else 1
        self._shape(rows, cols)
        var parents = List[Tensor]()
        parents.append(x)
        parents.append(weight)
        if use_into:
            self._refuse_overlap(into, rows * cols, True, "linear_into: output")
        var output = into if use_into else self._alloc(ex, rows * cols)
        if bias:
            var bt = bias.value()
            var b_at = self._use(ex, bt)
            var b = self._nodes[b_at]
            if b.rows != 1 or b.cols != cols:
                raise Error("linear: bias must have shape (1, outputs)")
            parents.append(bt)
            # the GEMM, its bias and (not softmax) its activation: one launch
            _gemm_epi(ex, a.value, w.value, output, rows, cols, inner, inner, 1, wbk, wbn,
                      EPI_BIAS_ACT, b.value, 0 if act == ACT_SOFTMAX else act, Float32(0.0), Float32(0.0))
        else:
            _gemm(ex, output, a.value, w.value, rows, cols, inner, inner, 1, wbk, wbn)
            if act != ACT_IDENTITY and act != ACT_SOFTMAX:
                var f = Args()
                f.p0 = output
                f.i0 = act
                ex.launch[OP_ACT](f, rows * cols)
        if act == ACT_SOFTMAX:
            # in place, as the MLP trainer's _act_launch
            var s = Args()
            s.p0 = output
            s.p1 = output
            s.i0 = act
            s.i1 = cols
            ex.launch[OP_SOFTMAX](s, rows)
        var saved = Args()
        saved.i0 = act
        if bias:
            saved.i1 = 1
        if weight_out_in:
            saved.i2 = 1  # lane w601: the weight is (outputs, inputs); _linear_vjp reads it so
        saved.f0 = l2
        saved.f1 = divisor
        var shape = self._lead_shape(a_at, cols)  # rank-N metadata only
        var t = self._record(ex, output, rows, cols, LINEAR, parents, saved)
        return self._with_shape(t, shape)

    def transpose[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        var n_at = self._use(ex, x)
        var n = self._nodes[n_at]
        var output = self._alloc(ex, n.rows * n.cols)
        # a view: the copy waits for its first dense reader (_use);
        # matmul reads n's buffer through strides and never copies
        var saved = Args()
        saved.p0 = n.value
        saved.i0 = n.rows
        saved.i1 = n.cols
        saved.i9 = 1
        return self._record(ex, output, n.cols, n.rows, TRANSPOSE, [x], saved)

    def _operand(self, i: Int) -> Tuple[FP, Int, Int, Int]:
        """matmul's view of node i: (buffer, row stride, column stride,
        1 when the node is a pending view read through strides).
        A dense node is (value, cols, 1, 0); a view of a rows x cols node
        P is (P's value, 1, rows, 1): element (r, c) is P's (c, r) word.
        A pending rank-N view (lane ag-rankn-core) is (its source, the
        strides _gemm_view gives, 1); matmul copies one _gemm_view refuses
        before it gets here."""
        var n = self._nodes[i]
        var one: Int = 1
        var zero: Int = 0
        if self._pending(i):
            if n.op != TRANSPOSE:
                var g = self._gemm_view(i)
                return (n.saved.p0, g[1], g[2], one)
            return (n.saved.p0, one, n.rows, one)
        return (n.value, n.cols, one, zero)

    def reshape[E: Exec](mut self, mut ex: E, x: Tensor, rows: Int, cols: Int) raises -> Tensor:
        self._shape(rows, cols)
        var n_at = self._use(ex, x)
        var n = self._nodes[n_at]
        if rows * cols != n.rows * n.cols:
            raise Error("reshape must preserve element count")
        var saved = Args()
        saved.i11 = Int(self._reads_view(n))
        return self._record(ex, n.value, rows, cols, RESHAPE, [x], saved)

    def detach[E: Exec](mut self, mut ex: E, x: Tensor) raises -> Tensor:
        """Create a constant view of x that stops gradient propagation."""
        var n_at = self._use(ex, x)
        var n = self._nodes[n_at]
        var shape = self._shapes[n_at]  # rank-N metadata only: x's shape
        var t = self.variable(ex, n.value, n.rows, n.cols, False)
        self._nodes[t._index].saved.i11 = Int(self._reads_view(n))
        return self._with_shape(t, shape)

    def _reduce[E: Exec](mut self, mut ex: E, x: Tensor, axis: Int, mean: Bool) raises -> Tensor:
        if axis < -1 or axis > 1:
            raise Error("reduction axis must be -1 (all), 0, or 1")
        var n_at = self._use(ex, x)
        var n = self._nodes[n_at]
        var rows = n.rows if axis == 1 else 1
        var cols = n.cols if axis == 0 else 1
        var count = n.rows * n.cols if axis == -1 else (n.rows if axis == 0 else n.cols)
        var output = self._alloc(ex, rows * cols)
        var factor = identical_div(Float32(1), Float32(count)) if mean else Float32(1)
        # arm_fold_word: this fold's launch also stores the curve word
        var word = self._word_armed and axis == AXIS_ALL
        if word:
            var partials = self._alloc(ex, fold_partials(n.rows, n.cols, axis))
            blocked_fold(ex, output, n.value, n.rows, n.cols, axis, factor, partials,
                         False, self._word_dst, self._word_factor, True)
            self._word_armed = False
        else:
            self._fold(ex, output, n.value, n.rows, n.cols, axis, factor)
        var a = Args()
        a.i0 = axis
        a.f0 = factor
        var out = self._record(ex, output, rows, cols, REDUCE, [x], a)
        if axis == AXIS_COLS:
            # rank-N metadata only: the leading dims and (1,) for rank >= 3
            var lead = self._lead_shape(n_at, 1)
            _ = self._with_shape(out, lead)
        if word:
            self._word_node = out._index
        return out

    def _fold[E: Exec](
        mut self, mut ex: E, dst: FP, src: FP, rows: Int, cols: Int, axis: Int, factor: Float32,
    ) raises:
        """dst = factor * (src summed over `axis`) as a blocked fold: blocks of
        ag_fold_block(extent) consecutive terms, each added ascending from
        +0.0 (OP_AG_REDUCE_PART, parallel over blocks x outputs), then each
        output's block partials added ascending from +0.0 (OP_AG_REDUCE_FOLD,
        parallel over outputs). One order on every executor. The partials
        are tape scratch (released with the graph's storage at reset)."""
        # The launches live in autograd/fold.mojo (blocked_fold), shared with
        # the losses and metrics so every sum in autograd has one order.
        var partials = self._alloc(ex, fold_partials(rows, cols, axis))
        blocked_fold(ex, dst, src, rows, cols, axis, factor, partials)

    def sum[E: Exec](mut self, mut ex: E, x: Tensor, axis: Int = -1) raises -> Tensor:
        """Sum all elements or one matrix axis, retaining reduced dimensions."""
        return self._reduce(ex, x, axis, False)

    def mean[E: Exec](mut self, mut ex: E, x: Tensor, axis: Int = -1) raises -> Tensor:
        return self._reduce(ex, x, axis, True)

    def mse_loss[E: Exec](mut self, mut ex: E, prediction: Tensor, target: Tensor) raises -> Tensor:
        var difference = self.subtract(ex, prediction, target)
        var square = self.multiply(ex, difference, difference)
        return self.mean(ex, square)

    def cross_entropy[E: Exec](mut self, mut ex: E, logits: Tensor, targets: Tensor) raises -> Tensor:
        """Mean cross-entropy with dense class weights, one row per example."""
        var a_at = self._use(ex, logits)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, targets)
        var b = self._nodes[b_at]
        if a.rows != b.rows or a.cols != b.cols:
            raise Error("cross-entropy targets must have the logits' shape")
        var logp = self.log_softmax(ex, logits)
        var weighted = self.multiply(ex, logp, targets)
        var rows = self.sum(ex, weighted, 1)
        var loss = self.mean(ex, rows)
        return self.scale(ex, loss, -1)

    def loss_terms[E: Exec](
        mut self, mut ex: E, prediction: Tensor, target: Tensor, kind: Int, delta: Float32 = 1,
    ) raises -> Tensor:
        """Per-element loss terms of two same-shape tensors, differentiable in
        both. kind is LS_MSE, LS_MAE, LS_HUBER (threshold `delta`) or
        LS_BCE_LOGITS (prediction holds logits) from autograd.loss_ops.
        autograd/losses.mojo reduces the terms with mean or sum."""
        ls_check_param(kind, delta)  # nn-losses: every elementwise kind and its scalar
        var a_at = self._use(ex, prediction)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, target)
        var b = self._nodes[b_at]
        if a.rows != b.rows or a.cols != b.cols:
            raise Error("loss target must have the prediction's shape")
        var tgt = target
        if Int(a.value) == Int(b.value):
            # one tensor as prediction and target (torch takes it: the loss and its gradient are 0): the target is
            # read from a copy (scale by 1, exact), so the node's two operands have their own buffers and gradients;
            # distinct operands, the only case before, take no added step
            tgt = self.scale(ex, target, Float32(1))
            b_at = self._use(ex, tgt)
            b = self._nodes[b_at]
        var output = self._alloc(ex, a.rows * a.cols)
        var args = Args()
        args.p0 = a.value
        args.p1 = b.value
        args.p2 = output
        args.i0 = kind
        args.f0 = delta
        ls_launch_terms(ex, kind, args, a.rows * a.cols)  # the kind's own kernel, chosen once here
        var saved = Args()
        saved.i0 = kind
        saved.f0 = delta
        return self._record(ex, output, a.rows, a.cols, LOSS_ELEM, [prediction, tgt], saved)

    def loss_reduced[E: Exec](
        mut self, mut ex: E, prediction: Tensor, target: Tensor, kind: Int, delta: Float32 = 1,
        mean: Bool = True, per_row: Bool = False,
    ) raises -> Tensor:
        """The mean (or, mean=False, the sum) of loss_terms(prediction,
        target, kind, delta) as one (1, 1) node: the terms are folded in
        the leaf chain and never stored (autograd/fold_ops.mojo; lane
        ag-pass6-fold, AUTOGRAD_LOSS_REDUCED). Value and gradients equal
        mean / sum of loss_terms bit for bit. per_row (lane nn-losses): the
        mean divides by the rows, not the elements (NLLLoss's mean over
        samples, KLDivLoss's batchmean)."""
        ls_check_param(kind, delta)  # nn-losses: every elementwise kind and its scalar
        var a_at = self._use(ex, prediction)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, target)
        var b = self._nodes[b_at]
        if a.rows != b.rows or a.cols != b.cols:
            raise Error("loss target must have the prediction's shape")
        var tgt = target
        if Int(a.value) == Int(b.value):
            # one tensor as prediction and target: read from a copy, as loss_terms
            tgt = self.scale(ex, target, Float32(1))
            b_at = self._use(ex, tgt)
            b = self._nodes[b_at]
        var count = a.rows * a.cols
        # Tape.mean's factor (and losses.reduction_factor's)
        var factor = identical_div(Float32(1), Float32(a.rows if per_row else count)) if mean else Float32(1)
        var output = self._alloc(ex, 1)
        var partials = self._alloc(ex, fold_partials(a.rows, a.cols, AXIS_ALL))
        var word = self._word_armed
        if word:
            loss_fold(ex, output, a.value, b.value, a.rows, a.cols, kind, delta, factor, partials,
                      self._word_dst, self._word_factor, True)
            self._word_armed = False
        else:
            loss_fold(ex, output, a.value, b.value, a.rows, a.cols, kind, delta, factor, partials)
        var saved = Args()
        saved.i0 = kind
        saved.f0 = delta
        saved.f1 = factor
        var out = self._record(ex, output, 1, 1, LOSS_REDUCED, [prediction, tgt], saved)
        if word:
            self._word_node = out._index
        return out

    def cross_entropy_rows[E: Exec](
        mut self, mut ex: E, logits: Tensor, codes: Tensor, code_flag: Int = 0,
    ) raises -> Tensor:
        """Per-row softmax cross-entropy (rows, 1) of logits (rows, classes)
        against class codes (rows, 1) held as float values. The codes take
        no gradient; a code that is not a whole class in [0, classes) gives
        NaN and, when `code_flag` (the address of a session's code flag word,
        autograd/ops_api.mojo) is given, sets that word to 1 (row_ops
        ce_code_flag; no added launch or wait)."""
        var a_at = self._use(ex, logits)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, codes)
        var b = self._nodes[b_at]
        if b.rows != a.rows or b.cols != 1:
            raise Error("cross-entropy codes must have shape (rows, 1)")
        if b.requires_grad:
            raise Error("cross-entropy codes cannot require a gradient")
        if Int(a.value) == Int(b.value):
            raise Error("cross-entropy logits and codes must be distinct tensors")
        var output = self._alloc(ex, a.rows)
        var args = Args()
        args.p0 = a.value
        args.p1 = b.value
        args.p2 = output
        args.i1 = a.cols
        if code_flag != 0:
            args.p3 = FP(unsafe_from_address=code_flag)
            args.i2 = 1
        ex.launch[OP_LS_CE_FWD](args, a.rows)
        return self._record(ex, output, a.rows, 1, LOSS_CE, [logits, codes], Args())

    def cross_entropy_classes[E: Exec](
        mut self, mut ex: E, logits: Tensor, codes: Tensor, reduction: Int, has_ignore: Bool, ignore_index: Int,
        weighted: Bool, weight: FP, code_flag: Int, sums_dst: Int = 0,
    ) raises -> Tensor:
        """torch.nn.functional.cross_entropy of logits (rows, classes) against class codes (rows, 1, float values)
        with ignore_index and a per-class weight, as one fused node (lane w601a, 2026-12-22): THE ONE BODY of the
        class-code cross-entropy of Session.cross_entropy, the top-level cross_entropy and a compiled model's loss.

        A row whose code is `ignore_index` (given when `has_ignore`; a value outside [0, classes)) contributes a zero
        loss and a zero gradient and is left out of the mean; `weighted`: `weight` holds the classes' weights
        (executor words, read only, no gradient) and row t's loss is w[y_t] times its term, the mean divided by the
        kept rows' weight sum (torch's weighted mean). `reduction`: 0 mean, 1 sum, 3 none (autograd/losses.mojo
        REDUCTION_*: the (rows, 1) losses). Every row ignored (or kept rows of weight sum 0) gives the mean as the
        quiet NaN word, as torch does, with +0.0 gradients on ignored rows. Any other code that is not a class
        gives NaN and, with `code_flag` (a session's flag word, 0 for none), sets it (the deferred code check).

        Launches: forward one row launch (two words a row: the loss and the kept weight), then for 'mean' one
        fold of both halves (the same launches as the fold of the losses alone) and one one-thread step; backward
        one row launch. With no weight and no ignored row the loss and the gradient are the words of
        cross_entropy_rows then mean: the same row term, the same fold, the same factor identical_div(1, rows).
        """
        var a_at = self._use(ex, logits)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, codes)
        var b = self._nodes[b_at]
        if b.rows != a.rows or b.cols != 1:
            raise Error("cross-entropy codes must have shape (rows, 1)")
        if b.requires_grad:
            raise Error("cross-entropy codes cannot require a gradient")
        if Int(a.value) == Int(b.value):
            raise Error("cross-entropy logits and codes must be distinct tensors")
        if reduction != _CE_MEAN and reduction != _CE_SUM and reduction != _CE_NONE:
            raise Error("cross-entropy reduction must be mean (0), sum (1) or none (3)")
        var rows = a.rows
        var terms = self._alloc(ex, 2 * rows)
        var args = Args()
        args.p0 = a.value
        args.p1 = b.value
        args.p2 = terms
        args.i1 = a.cols
        args.i5 = rows
        if has_ignore:
            args.i3 = ignore_index
            args.i4 = 1
        if code_flag != 0:
            args.p3 = FP(unsafe_from_address=code_flag)
            args.i2 = 1
        var saved = Args()
        # i7 = 1 marks this form of LOSS_CE (the kept rows); i0 the upstream's form of row_ops ce_kept_row_scale
        saved.i7 = 1
        if weighted:
            args.p4 = weight
            saved.p0 = weight
            saved.i1 = 1
            ex.launch[OP_LS_CE_KEPT_WFWD](args, rows)
        else:
            ex.launch[OP_LS_CE_KEPT_FWD](args, rows)
        if reduction == _CE_NONE:
            saved.i0 = 0
            return self._record(ex, terms, rows, 1, LOSS_CE, [logits, codes], saved)
        var output = self._alloc(ex, 1)
        if reduction == _CE_SUM:
            saved.i0 = 1
            self._fold(ex, output, terms, rows, 1, AXIS_ALL, Float32(1))
            return self._record(ex, output, 1, 1, LOSS_CE, [logits, codes], saved)
        # 'mean': the losses and the kept weights, a (2, rows) source folded along its columns in one fold. Lane w600a:
        # with `sums_dst` (a compiled fit's epoch curve, autograd/model.mojo `_model_fit_state`) the fold writes its two
        # words [kept terms' sum, kept weights' sum] there, the caller's kept buffer, instead of tape storage: no launch
        # added, nothing per row; 0 (every other caller): tape storage, as before
        var sums = FP(unsafe_from_address=sums_dst) if sums_dst != 0 else self._alloc(ex, 2)
        self._fold(ex, sums, terms, 2, rows, AXIS_COLS, Float32(1))
        var inv = self._alloc(ex, 1)
        var m = Args()
        m.p0 = sums
        m.p1 = output
        m.p2 = inv
        ex.launch[OP_LS_CE_KEPT_MEAN](m, 1)
        saved.i0 = 2
        saved.p1 = inv
        return self._record(ex, output, 1, 1, LOSS_CE, [logits, codes], saved)

    def softmax_cross_entropy[E: Exec](mut self, mut ex: E, logits: Tensor, codes: Tensor) raises -> Tensor:
        """Mean softmax cross-entropy of logits (rows, classes) against class
        codes (rows, 1, the class index as a float value), as one node.

        The value and the logits' gradient equal those of
        cross_entropy_rows followed by mean, bit for bit; the backward is a
        single launch that writes (softmax - onehot) / rows into the
        logits' gradient. The codes take no gradient; a code outside
        [0, classes) gives NaN.

        Example::

            var logits = tape.linear(ex, h, w, b)
            var loss = tape.softmax_cross_entropy(ex, logits, codes)
            tape.backward(ex, loss)
        """
        # LAUNCHES (read from the code). cross_entropy_rows + mean: forward
        # 3 (OP_LS_CE_FWD, the two-launch blocked fold), backward 2
        # (OP_AG_REDUCE_VJP, OP_LS_CE_VJP). Tape.cross_entropy (dense
        # targets): forward 7, backward 5. This node: forward 3 (the same
        # row losses and the same fold; a mean in one launch would need a
        # serial or an unpinned reduction), backward 1 (OP_P1_SCE_VJP).
        var a_at = self._use(ex, logits)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, codes)
        var b = self._nodes[b_at]
        if b.rows != a.rows or b.cols != 1:
            raise Error("cross-entropy codes must have shape (rows, 1)")
        if b.requires_grad:
            raise Error("cross-entropy codes cannot require a gradient")
        if Int(a.value) == Int(b.value):
            raise Error("cross-entropy logits and codes must be distinct tensors")
        var terms = self._alloc(ex, a.rows)
        var args = Args()
        args.p0 = a.value
        args.p1 = b.value
        args.p2 = terms
        args.i1 = a.cols
        ex.launch[OP_LS_CE_FWD](args, a.rows)
        var output = self._alloc(ex, 1)
        # Tape.mean's factor and fold over the (rows, 1) row losses
        var factor = identical_div(Float32(1), Float32(a.rows))
        self._fold(ex, output, terms, a.rows, 1, AXIS_ALL, factor)
        var saved = Args()
        saved.f0 = factor
        return self._record(ex, output, 1, 1, LOSS_SCE, [logits, codes], saved)

    def custom[E: Exec](
        mut self, mut ex: E, inputs: List[Tensor], output: FP,
        rows: Int, cols: Int, tag: Int, saved: Args,
    ) raises -> Tensor:
        """Record an already executed native operation with a custom backward tag.

        Keep output and saved buffers alive and unchanged through backward.
        Pass its BackwardRules implementation to backward_with_rules().
        """
        if tag < 0 or tag > (1 << 30):
            raise Error("custom operation tag is out of range")
        var args = saved
        # The tag is metadata; all Args slots remain available to the rule.
        var result = self._record(ex, output, rows, cols, CUSTOM, inputs, args)
        self._nodes[result._index].op = CUSTOM + tag
        return result

    def custom_into[E: Exec](
        mut self, mut ex: E, inputs: List[Tensor], output: FP, grad_destination: FP,
        rows: Int, cols: Int, tag: Int, saved: Args,
    ) raises -> Tensor:
        """Like custom(), with the operation's gradient held in caller storage.

        `grad_destination` holds rows * cols floats of this executor. Pass
        the same storage as the seed of backward_with_rules() and the seed
        is used in place, without a copy. Keep it unchanged through
        backward, and do not let it overlap any tensor of the graph other
        than that seed.
        """
        if tag < 0 or tag > (1 << 30):
            raise Error("custom operation tag is out of range")
        self._shape(rows, cols)
        self._refuse_overlap(output, rows * cols, True, "custom_into: output")
        self._refuse_overlap(grad_destination, rows * cols, True, "custom_into: grad_destination")
        if _ranges_overlap(Int(output), rows * cols, Int(grad_destination), rows * cols):
            raise Error("custom_into: grad_destination overlaps output")
        var args = saved
        var result = self._record(ex, output, rows, cols, CUSTOM, inputs, args, False, grad_destination, True)
        self._nodes[result._index].op = CUSTOM + tag
        return result

    def custom_into_shared[E: Exec](
        mut self, mut ex: E, inputs: List[Tensor], output: FP, shares: Tensor,
        rows: Int, cols: Int, tag: Int, saved: Args,
    ) raises -> Tensor:
        """Like custom_into(), with the operation's gradient held in the
        gradient storage of `shares`, one of its inputs.

        Use it for an operation whose vector-Jacobian product into `shares`
        is the identity, as a residual add's is into its branch: the two
        gradients are then one buffer and the backward copies nothing.
        `shares` must have this output's element count and hold its
        gradient in caller storage (custom_into, custom_into_shared or
        variable_into). Its rule must leave that destination as it is.
        Every other overlap is refused as in custom_into.
        """
        if tag < 0 or tag > (1 << 30):
            raise Error("custom operation tag is out of range")
        self._shape(rows, cols)
        var si = self._check(shares)
        var found = False
        for t in inputs:  # driver-loop: over node inputs
            if t._index == si:
                found = True
        if not found:
            raise Error("custom_into_shared: shares must be one of the inputs")
        var s = self._nodes[si]
        if self._recording and (not s.requires_grad or not s.caller_grad):
            raise Error("custom_into_shared: shares must hold its gradient in caller storage")
        if s.rows * s.cols != rows * cols:
            raise Error("custom_into_shared: shares must have the output's element count")
        var group = self._alias_root(si)
        self._refuse_overlap(output, rows * cols, True, "custom_into_shared: output")
        self._refuse_overlap(s.grad, rows * cols, True, "custom_into_shared: shared gradient", group)
        if _ranges_overlap(Int(output), rows * cols, Int(s.grad), rows * cols):
            raise Error("custom_into_shared: the shared gradient overlaps output")
        var args = saved
        var result = self._record(ex, output, rows, cols, CUSTOM, inputs, args, False, s.grad, True)
        self._nodes[result._index].op = CUSTOM + tag
        if self._recording:
            self._nodes[result._index].alias_of = group
        return result

    def binary_recorded[E: Exec](
        mut self, mut ex: E, x: Tensor, y: Tensor, op: Int, output: FP,
        grad_destination: FP = dummy_ptr(), caller_grad: Bool = False,
    ) raises -> Tensor:
        """Record an already executed add/subtract/multiply/divide.

        `output` already holds the broadcast result of x op y (computed by
        the caller's own kernel); nothing is launched. The backward is the
        tape's own binary VJP, which reads the operands' values (multiply,
        divide) and `output` (divide). With caller_grad=True the gradient
        lands in `grad_destination`, as in custom_into.
        """
        if op != ADD and op != SUBTRACT and op != MULTIPLY and op != DIVIDE:
            raise Error("binary_recorded takes ADD, SUBTRACT, MULTIPLY or DIVIDE")
        var a_at = self._use(ex, x)
        var a = self._nodes[a_at]
        var b_at = self._use(ex, y)
        var b = self._nodes[b_at]
        if (a.rows != b.rows and a.rows != 1 and b.rows != 1) or (a.cols != b.cols and a.cols != 1 and b.cols != 1):
            raise Error("incompatible tensor shapes for broadcasting")
        var rows = max(a.rows, b.rows)
        var cols = max(a.cols, b.cols)
        self._shape(rows, cols)
        self._refuse_overlap(output, rows * cols, True, "binary_recorded: output")
        if caller_grad:
            self._refuse_overlap(grad_destination, rows * cols, True, "binary_recorded: grad_destination")
            if _ranges_overlap(Int(output), rows * cols, Int(grad_destination), rows * cols):
                raise Error("binary_recorded: grad_destination overlaps output")
        return self._record(ex, output, rows, cols, op, [x, y], Args(), False,
                            grad_destination, caller_grad)

    def _binary_vjp[E: Exec](
        mut self, mut ex: E, n: _Node, edge: Int, contribution: FP, rows: Int, cols: Int,
    ) raises:
        """Operand `edge`'s VJP of binary node n into `contribution` (the
        operand's shape rows x cols). The elementwise VJP is computed at the
        output's shape; a broadcast operand's gradient is that matrix summed
        over the broadcast axis (or all of it, for a scalar operand) by the
        blocked fold (_fold), never one thread per gradient element."""
        var left = self._nodes[self._parents[n.start]]
        var right = self._nodes[self._parents[n.start + 1]]
        var a = Args()
        a.i1 = n.op
        a.i2 = n.rows
        a.i3 = n.cols
        a.i4 = left.rows
        a.i5 = left.cols
        a.i6 = right.rows
        a.i7 = right.cols
        a.i8 = edge
        a.p3 = n.grad
        # Bind only the slots the kind reads (op_ag_bin_vjp), each buffer once.
        if n.op == MULTIPLY:
            a.p0 = left.value
            if Int(right.value) == Int(left.value):
                a.i10 = 1
            else:
                a.p1 = right.value
        elif n.op == DIVIDE:
            a.p1 = right.value
            if edge == 1:
                a.p2 = n.value
        var reduce_rows = rows < n.rows
        var reduce_cols = cols < n.cols
        if not reduce_rows and not reduce_cols:
            a.p4 = contribution
            ex.launch[OP_AG_BIN_VJP](a, n.rows * n.cols)
            return
        var axis = AXIS_ALL if reduce_rows and reduce_cols else (AXIS_ROWS if reduce_rows else AXIS_COLS)
        if n.op == ADD or (n.op == SUBTRACT and edge == 0):
            # The elementwise VJP is the upstream itself (ftz(g), stored
            # flushed), and the fold flushes each term on load, so folding
            # n.grad directly gives the same bits without the elementwise
            # launch or its scratch. (Not the subtraction's right operand:
            # -1 * fold(g) and fold(-g) differ in the sign of a zero sum.)
            self._fold(ex, contribution, n.grad, n.rows, n.cols, axis, Float32(1))
            return
        # Lane ag-pass2-kernels: the VJP terms go straight into the blocked
        # fold's partials (OP_AGK_BIN_VJP_PART), the same terms in the same
        # order as OP_AG_BIN_VJP into an output-sized scratch then
        # OP_AG_REDUCE_PART: one launch and one write + read of the
        # rows x cols matrix fewer, the same bits.
        var block = fold_block(n.rows, n.cols, axis)
        a.i0 = axis
        a.i9 = block
        var extent = n.rows * n.cols if axis == AXIS_ALL else (n.rows if axis == AXIS_ROWS else n.cols)
        var outputs = 1 if axis == AXIS_ALL else (n.cols if axis == AXIS_ROWS else n.rows)
        if fold_single_launch(n.rows, n.cols, axis):
            # Lane ag-pass3-fold (AUTOGRAD_FOLD_V2): one block an output, so
            # the one launch writes the contribution (+0.0 + the chain, the
            # fold's one-partial chain at factor 1): the same bits, no
            # partials and no second launch. p4 is unused: left unbound.
            a.p5 = contribution
            a.i11 = 1
            ex.launch[OP_AGK_BIN_VJP_PART](a, outputs)
            return
        var partials = self._alloc(ex, fold_partials(n.rows, n.cols, axis))
        a.p4 = partials
        ex.launch[OP_AGK_BIN_VJP_PART](a, ((extent + block - 1) // block) * outputs)
        blocked_fold_finish(ex, contribution, partials, n.rows, n.cols, axis, Float32(1))

    def backward[E: Exec](mut self, mut ex: E, output: Tensor, accumulate: Bool = False) raises:
        """Differentiate a scalar, clearing gradients unless accumulate=True."""
        self.backward_scalar_with_rules(ex, output, NoCustomRules(), accumulate)

    def backward_scalar_with_rules[E: Exec, R: BackwardRules](
        mut self, mut ex: E, output: Tensor, rules: R, accumulate: Bool = False,
    ) raises:
        """Differentiate a scalar using native custom backward rules."""
        var n = self._nodes[self._check(output)]
        if n.inferred:
            raise Error(_INFERRED_REFUSAL)
        if n.rows * n.cols != 1:
            raise Error("non-scalar backward requires an explicit seed tensor")
        self._refuse_stale_with(output._index, rules)
        self._profile_phase(PROFILE_OTHER)
        if not n.requires_grad:
            raise Error("output has no differentiable ancestors")
        # lane w1200b: the scalar backward writes its seed into the root's own gradient buffer; a root recorded
        # without one (`_lazy`) has nowhere to hold it. A placed step leaves its outputs and the loss their buffers
        # (autograd/program_optimize.mojo `step_placement_of`), and every tensor operation's door records a node of
        # its own for its answer (read door by door, lane w1251: ~/mojolearn-evidence/w1251/doors.md), so no step of
        # today records its root so.
        # Lane w1251: SUCH A ROOT IS ANSWERED, NOT REFUSED. Lane w1200b raised here ("the backward's root was recorded
        # without gradient storage"): a refusal a caller could meet, where the build before the plan answered, the
        # day a door of another family answers its operand's own node for a program's output. The seed is then a word
        # of the call's own, as an accumulating leaf's is; `_backward` takes the root's buffer where it takes every
        # such node's (its lines under "a root of that kind") and copies the seed in: one fill and one copy of one
        # word for the one fill. A root recorded with its buffer, every root of today, runs the statements it ran:
        # the test that raised is the test that picks the seed.
        var lazy_root = False
        comptime if STEP_LAZY_GRADIENTS:
            lazy_root = self._lazy_node(n)
        var cursor = self._cursor
        # The seed 1 is written straight into the root's own gradient (one
        # launch, no seed copy) unless the root is a leaf whose gradient
        # accumulates, which must add the 1 to what it holds.
        var seed: FP
        if (accumulate and n.op == LEAF) or lazy_root:
            seed = self._alloc(ex, 1)
        else:
            # AUTOGRAD_GRAD_ALIAS: the root's own buffer, never one it
            # borrowed in an earlier backward (a caller's seed)
            seed = n.own_grad
        _fill(ex, seed, 1, 1)
        try:
            self._backward(ex, output, seed, rules, accumulate)
        except e:
            self._cursor = cursor
            raise e
        self._cursor = cursor
        self._profile_phase(PROFILE_BACKWARD)

    def backward_from[E: Exec](
        mut self, mut ex: E, output: Tensor, seed: Tensor, accumulate: Bool = False,
    ) raises:
        """Compute a vector-Jacobian product using a seed of the output's shape.

        The seed may be read in place rather than copied: keep its storage
        unchanged until you have read the gradients of this backward. The
        output's gradient is then the seed's storage itself.
        """
        self.backward_with_rules(ex, output, seed, NoCustomRules(), accumulate)

    def backward_from_preactivation[E: Exec](
        mut self, mut ex: E, output: Tensor, seed: Tensor, accumulate: Bool = False,
    ) raises:
        """Backpropagate a seed that is the gradient with respect to a linear
        output's pre-activation (x @ W + b), not its activated output.

        Use it when the loss derivative already includes the output
        activation, as the softmax or sigmoid with log loss derivative
        p - y does. `output` comes from linear or linear_into and `seed` has
        its shape. The seed is read in place (no copy); keep it unchanged
        until backward finishes. The output's own gradient is not stored.
        """
        self.backward_from_preactivation_with_rules(ex, output, seed, NoCustomRules(), accumulate)

    def backward_from_preactivation_with_rules[E: Exec, R: BackwardRules](
        mut self, mut ex: E, output: Tensor, seed: Tensor, rules: R, accumulate: Bool = False,
    ) raises:
        var n = self._nodes[self._check(output)]
        var s_at = self._use(ex, seed)
        var s = self._nodes[s_at]
        if n.op != LINEAR:
            raise Error("backward_from_preactivation takes an output of linear or linear_into")
        if n.rows != s.rows or n.cols != s.cols:
            raise Error("backward seed shape must equal output shape")
        self._refuse_stale_with(output._index, rules)
        if n.requires_grad:
            self._refuse_seed_overlap(output._index, s.value, accumulate)
        self._profile_phase(PROFILE_OTHER)
        var cursor = self._cursor
        try:
            self._backward(ex, output, s.value, rules, accumulate, True)
        except e:
            self._cursor = cursor
            raise e
        self._cursor = cursor
        self._profile_phase(PROFILE_BACKWARD)

    def _linear_dz[E: Exec](mut self, mut ex: E, i: Int) raises -> FP:
        """dL/dZ of linear node i from its output gradient dY: dY itself
        without an activation; act'(Y) applied in place (OP_ACT_BWD, the
        hand path's body) for an elementwise one; the softmax VJP into
        backward scratch for softmax."""
        var n = self._nodes[i]
        var act = n.saved.i0
        if act == ACT_IDENTITY:
            return n.grad
        if act == ACT_SOFTMAX:
            var d = self._alloc(ex, n.rows * n.cols)
            var s = Args()
            s.p0 = n.value
            s.p1 = n.grad
            s.p2 = d
            s.i0 = 0
            s.i1 = n.cols
            ex.launch[OP_AG_SOFTMAX_VJP](s, n.rows)
            return d
        var a = Args()
        a.p0 = n.grad
        a.p1 = n.value
        a.i0 = act
        ex.launch[OP_ACT_BWD](a, n.rows * n.cols)
        self._nodes[i].grad_preact = True
        return n.grad

    def _linear_vjp[E: Exec](
        mut self, mut ex: E, n: _Node, edge: Int, dst: FP, first: Bool, dz: FP, consumers: List[Int],
        db_dst: FP, fuse_db: Bool,
    ) raises:
        """Edge `edge` of linear node n into `dst` (the parent's gradient
        for a first contribution, else scratch), from dz = dL/dZ. The calls
        and arguments are the hand MLP backward's (sequence/mlp_fit.mojo).
        fuse_db (AUTOGRAD_PASS3_DB): edge 1's launch also writes the bias
        gradient into db_dst (edge 2's destination), and edge 2 launches
        nothing."""
        var xi = self._parents[n.start]
        var x = self._nodes[xi]
        var w = self._nodes[self._parents[n.start + 1]]
        var rows = n.rows
        var fi = x.cols
        var fo = n.cols
        var divisor = n.saved.f1
        # lane w601: a node whose weight is (outputs, inputs) (torch's layout; never with l2 or a
        # divisor) takes dW = dz^T x into that layout and dX = dz W with W read densely
        var out_in = n.saved.i2 == 1
        if edge == 1 and out_in:
            _gemm(ex, dst, dz, x.value, fo, fi, rows, 1, fo, fi, 1)
        elif edge == 1:
            # dW = x^T dz (+ l2 W) / divisor
            if divisor > 0:
                # (fuse_db: + db = colsum(dz) / divisor from the same launch)
                _gemm_epi(ex, x.value, dz, dst, fi, fo, rows, 1, fi, fo, 1,
                          EPI_L2GRAD, w.value, 0, n.saved.f0, divisor, db_dst, fuse_db)
            else:
                _gemm(ex, dst, x.value, dz, fi, fo, rows, 1, fi, fo, 1)
        elif edge == 2:
            if fuse_db:
                return  # written by edge 1's launch
            # db = column sum of dz over the rows (/ divisor)
            # More rows than one fold block: the blocked fold (chains of
            # ag_fold_block(rows), parallel over blocks x columns), not
            # one serial chain over every row a column. One block is the
            # column sum's chain, so the one-launch column sum stays.
            var blocked = rows > ag_fold_block(rows)
            if blocked:
                var partials = self._alloc(ex, fold_partials(rows, fo, AXIS_ROWS))
                blocked_fold(ex, dst, dz, rows, fo, AXIS_ROWS, divisor if divisor > 0 else Float32(1),
                             partials, divisor > 0)
            else:
                var c = Args()
                c.p0 = dz
                c.p1 = dst
                c.i0 = rows
                c.i2 = fo
                if divisor > 0:
                    c.f0 = divisor
                    ex.launch[OP_COLSUM_DIV](c, fo)
                else:
                    ex.launch[OP_COLSUM](c, fo)
        else:
            # dX = dz W^T. When x is a linear node whose only consumer is
            # this node, its activation derivative rides in the epilogue
            # and x's gradient holds its pre-activation gradient: the hand
            # path's EPI_ACT_BWD (act' read from x's output values).
            var x_act = x.saved.i0
            # W^T(k, n) = W(n, k) of a dense (inputs, outputs) W: strides (1, fo); a dense
            # (outputs, inputs) W is read as it lies: (fi, 1)
            var wbk = fi if out_in else 1
            var wbn = 1 if out_in else fo
            if first and consumers[xi] == 1 and x.op == LINEAR and x_act != ACT_SOFTMAX:
                _gemm_epi(ex, dz, w.value, dst, rows, fi, fo, fo, 1, wbk, wbn,
                          EPI_ACT_BWD, x.value, x_act, Float32(0.0), Float32(0.0))
                if x_act != ACT_IDENTITY:
                    self._nodes[xi].grad_preact = True
            else:
                _gemm(ex, dst, dz, w.value, rows, fi, fo, fo, 1, wbk, wbn)

    def _borrows(self, p: _Node) -> Bool:
        """AUTOGRAD_GRAD_ALIAS: whether node p may take a pass-through
        gradient buffer (a consumer's, or the seed) as its own: a recorded,
        tape-owned intermediate whose backward never writes its own gradient
        (not a leaf, not linear, which applies act' in place, not custom,
        not in an alias group)."""
        return (p.requires_grad and not p.inferred and p.op != LEAF and p.op < CUSTOM and p.op != LINEAR
                and not p.caller_grad and p.alias_of < 0)

    def _pair_backward[E: Exec](
        mut self, mut ex: E, n: _Node, dz: FP, contributions: List[FP], first: List[Bool],
        consumers: List[Int], mut paired: List[Bool],
    ) raises:
        """AUTOGRAD_PAIR: linear or matmul node n's dX, dW and (fused db)
        bias gradient in one OP_AGC_LINEAR_PAIR launch into the edges'
        destinations, with the arguments _linear_vjp (or the matmul VJP)
        gives each launch; marks the edges written in `paired`. Launches
        nothing where the rule in the AUTOGRAD_PAIR comment says no."""
        var xi = self._parents[n.start]
        var x = self._nodes[xi]
        var w = self._nodes[self._parents[n.start + 1]]
        if not x.requires_grad or not w.requires_grad:
            return
        if Int(x.value) == Int(w.value):
            return  # x @ x: one buffer would fill two slots of the launch
        var rows = n.rows
        var fi = x.cols
        var fo = n.cols
        var c0 = contributions[0]
        var c1 = contributions[1]
        if Int(c0) == Int(c1) or Int(c0) == Int(dz) or Int(c1) == Int(dz):
            return
        var dx_epi = 0
        var x_act = 0
        var dw_epi = 0
        var db = False
        var alpha = Float32(0.0)
        var divisor = Float32(0.0)
        # lane w601a: torch's (outputs, inputs) weight (Session.linear, multihead_attention) pairs too: its dX reads
        # W through the strides (fi, 1) and its dW is dz^T x; the words are _linear_vjp's (one compare a node)
        var out_in = n.op == LINEAR and n.saved.i2 == 1
        if n.op == LINEAR:
            var xa = x.saved.i0
            # _linear_vjp edge 0's epilogue rule
            if first[0] and consumers[xi] == 1 and x.op == LINEAR and xa != ACT_SOFTMAX:
                dx_epi = EPI_ACT_BWD
                x_act = xa
            if n.saved.f1 > 0:
                divisor = n.saved.f1
                alpha = n.saved.f0
                dw_epi = EPI_L2GRAD
            # _backward's fuse_db rule (W's gradient is wanted, checked above)
            db = (n.count == 3 and n.saved.i1 == 1 and n.saved.f1 > 0
                  and self._nodes[self._parents[n.start + 2]].requires_grad)
        # The route rule (AUTOGRAD_PAIR comment): neither product on the tile,
        # and no few-cell long-K weight product.
        if seq_gemm_route(rows, fi, fo, dx_epi != 0) == GR_TILE:
            return
        if seq_gemm_route(fi, fo, rows, dw_epi != 0 or db) == GR_TILE:
            return
        if fi * fo <= 1024 and rows >= 32768:
            return
        var a = Args()
        a.p0 = x.value
        a.p1 = w.value
        a.p2 = dz
        a.p3 = c0
        a.p4 = c1
        a.i0 = rows
        a.i1 = fi
        a.i2 = fo
        a.i3 = dx_epi
        a.i4 = x_act
        a.i5 = dw_epi
        a.f0 = alpha
        a.f1 = divisor
        var threads = rows * fi + fi * fo
        if db:
            a.p5 = contributions[2]
            a.i6 = 1
            threads += fo
        if out_in:
            ex.launch[OP_AGC_LINEAR_PAIR_T](a, threads)
        else:
            ex.launch[OP_AGC_LINEAR_PAIR](a, threads)
        if dx_epi != 0 and x_act != ACT_IDENTITY:
            self._nodes[xi].grad_preact = True
        paired[0] = True
        paired[1] = True
        if db:
            paired[2] = True

    def backward_with_rules[E: Exec, R: BackwardRules](
        mut self, mut ex: E, output: Tensor, seed: Tensor, rules: R, accumulate: Bool = False,
    ) raises:
        var n = self._nodes[self._check(output)]
        var s_at = self._use(ex, seed)
        var s = self._nodes[s_at]
        if n.inferred:
            raise Error(_INFERRED_REFUSAL)
        if n.rows != s.rows or n.cols != s.cols:
            raise Error("backward seed shape must equal output shape")
        self._refuse_stale_with(output._index, rules)
        if n.requires_grad:
            self._refuse_seed_overlap(output._index, s.value, accumulate)
        self._profile_phase(PROFILE_OTHER)
        var cursor = self._cursor
        try:
            self._backward(ex, output, s.value, rules, accumulate)
        except e:
            self._cursor = cursor
            raise e
        self._cursor = cursor
        self._profile_phase(PROFILE_BACKWARD)

    def _backward[E: Exec, R: BackwardRules](
        mut self, mut ex: E, output: Tensor, seed: FP, rules: R, accumulate: Bool,
        preact: Bool = False,
    ) raises:
        var root = self._check(output)
        if self._nodes[root].inferred:
            raise Error(_INFERRED_REFUSAL)
        if not self._nodes[root].requires_grad:
            raise Error("output has no differentiable ancestors")
        var active = List[Bool]()
        # Edges from differentiated nodes into each node (a linear node's
        # dX epilogue may apply its input's act' only for a sole consumer).
        var consumers = List[Int]()
        self._mark_active(root, active, consumers)
        # Refusals before any gradient is touched: an unregistered custom
        # rule, or a node kind with no backward rule (lane ag-ho-core: an
        # unknown kind used to fall through to the unary VJP's g * scale).
        for i in range(root + 1):  # driver-loop: over graph nodes
            if not active[i]:
                continue
            var kind = self._nodes[i].op
            if kind >= CUSTOM and not rules.supports(kind - CUSTOM):
                raise Error("custom backward rule not registered")
            if kind < CUSTOM and not _first_order_kind(kind):
                raise Error("autograd: no backward rule for operation kind " + String(kind))
        # GRADIENT WRITE INVARIANT (lane ag-fusion). Gradients are never
        # zero-filled before use. touched[i] says node i's gradient already
        # holds a contribution. The FIRST contribution to a parent is written
        # by the VJP (or matmul GEMM) directly into the parent's grad; only
        # later contributions go to scratch and are added with ACCUMULATE in
        # the same order as before. That is bit for bit the old zero,
        # copy-first, add-the-rest schedule. A VJP reads parent VALUES and
        # the node's own grad, never a parent's grad, so writing the parent's
        # grad in place is safe. Leaves start touched only when
        # accumulate=True and they already hold a gradient (a leaf never
        # written before takes its first contribution in place, so where
        # that contribution is -0.0 it keeps the sign the old 0 + c fill
        # dropped). After the traversal an unreached differentiable leaf is
        # zeroed (gradient 0); an unreached intermediate has no gradient
        # (gradient() refuses).
        #
        # LAUNCHES THE TRAVERSAL ADDS (lane ag-pass1-launches, from the code;
        # the operations' own VJP launches are listed at each operation).
        # Before this pass, per backward and per node:
        #   seed: scalar backward fill + copy (2); explicit seed copy 1
        #   custom node: 1 zero fill per input (zeroed_destination True in
        #     every rule set but the recurrent one)
        #   later contribution to an input: scratch VJP + 1 ACCUMULATE
        #     (a same-shape add: its 1 copy VJP + 1 ACCUMULATE)
        #   broadcast add operand: elementwise VJP 1 + fold 2
        #   reshape, first contribution: 1 copy
        #   accumulate=True leaf never written before: 1 fill
        # After:
        #   seed: scalar backward 1 fill into the root's gradient (none
        #     copied); explicit seed copy 1, 0 when the root's gradient is
        #     the seed's storage (custom_into / variable_into)
        #   custom node: a fill only where the rule asks for one (the
        #     transformer, Mamba-1 and Mamba-2 rules ask for none); 0
        #     scratch and 0 ACCUMULATE for a writes_total input
        #   later contribution: same-shape add 1 ACCUMULATE straight from
        #     the upstream (no VJP launch); others unchanged
        #   broadcast add operand: fold 2 (the upstream folded directly)
        #   reshape, first contribution: 0 when the operand is consumed only
        #     there and its gradient is tape storage (it shares the buffer)
        #   accumulate=True leaf never written before: 0
        var touched = List[Bool](length=len(self._nodes), fill=False)
        # a first-order backward: gradient() reads the gradient buffers again
        # (grad_of keeps the last recorded backward's tensors)
        self._recorded_live = False
        for i in range(len(self._nodes)):  # driver-loop: over graph nodes
            self._nodes[i].grad_preact = False
            # every node back on its own buffer: a buffer borrowed by an
            # earlier backward (a reshape's, an add's, a caller's seed)
            # is never written by this one
            self._nodes[i].grad = self._nodes[i].own_grad
            var n = self._nodes[i]
            if not n.requires_grad:
                continue
            if accumulate and n.op == LEAF:
                # A leaf never written before holds no value to add to: it
                # stays untouched, so its first contribution is written in
                # place like any other (no fill before use) and, if no path
                # reaches it, the zero fill after the traversal gives it 0.
                if n.grad_ready:
                    touched[i] = True
            else:
                self._nodes[i].grad_ready = False
        # Preserve the seed before overwriting a leaf root's gradient. A
        # pre-activation seed (backward_from_preactivation) is read in place
        # as the root linear node's dZ: no copy.
        # lane w1233 (the plan is the default: CARE): whether this graph holds ANY node recorded without a gradient
        # buffer, read ONCE a backward into a local. No node is recorded on this tape while its backward walks (the
        # lists `touched` and `_lazy_owner` are sized here), so the count cannot move. A graph that holds none, every
        # graph but a placed fit's step, then tests a local Bool a walked node and an edge where the walk read the
        # tape's field each time; it runs no other statement of the plan
        var lazy_walk = False
        comptime if STEP_LAZY_GRADIENTS:
            # lane w1200b: a graph with nodes whose gradient buffer this walk takes (the note at the file's head); a
            # root of that kind that does not borrow the seed takes its buffer here, before the seed is copied into it
            lazy_walk = self._lazy_count > 0
            if lazy_walk:
                self._lazy_begin()
                if not preact and self._lazy_node(self._nodes[root]) and not self._borrows(self._nodes[root]):
                    # (lane w1218, the four takes: the buffer into a local first, then the one store into the node: a call
                    # that takes `mut self` as the value assigned to a field reached through `self` is a form this file
                    # compiles nowhere else)
                    var mark = self._cursor
                    var root_words = self._nodes[root].rows * self._nodes[root].cols
                    var taken_root = self._lazy_take(ex, root, root_words, mark)
                    self._nodes[root].grad = taken_root
        # lane w1453 (the default walk pays: CARE): whether this graph holds ANY node marked wide (`_wide_nodes`: a float64
        # tensor), read ONCE a backward into a local, as `lazy_walk` above. A graph that holds none, every graph of
        # float32 tensors, tests that local beside each ACCUMULATE launch (a later contribution alone) and runs no other
        # statement of this; one that holds one marks its nodes once here
        var wide_walk = len(self._wide_nodes) > 0
        var wide = List[Bool]()
        if wide_walk:
            wide = List[Bool](length=len(self._nodes), fill=False)
            for k in range(len(self._wide_nodes)):  # small-loop(the graph's float64 tensors)
                wide[self._wide_nodes[k]] = True
        if preact:
            pass
        elif touched[root]:
            if wide_walk and wide[root]:
                _accumulate_wide(ex, self._nodes[root].grad, seed, self._nodes[root].rows * self._nodes[root].cols)
            else:
                _accumulate(ex, self._nodes[root].grad, seed, self._nodes[root].rows * self._nodes[root].cols)
        elif Int(self._nodes[root].grad) != Int(seed):
            if self._borrows(self._nodes[root]):
                # the root borrows the seed: no copy (the seed is read in
                # place; nothing in this backward writes the root's gradient)
                self._nodes[root].grad = seed
            else:
                _copy(ex, self._nodes[root].grad, seed, self._nodes[root].rows * self._nodes[root].cols)
        touched[root] = True
        # ACCUMULATION ORDER (plan NATIVE_AUTOGRAD (git history), "Accumulation
        # order"): contributions to a gradient are applied in decreasing
        # consumer index, the inputs of one consumer in increasing edge
        # order; the first is written, later ones added. last_node/last_edge
        # hold each gradient's previous contribution; a violation refuses.
        # The index is the order the user's program CREATED its operations in,
        # so the sum's association is the program's own: a rewrite of a graph
        # that is differentiated keeps the relative order of the readers of
        # every value (test identity.w1133.gradient-order).
        var last_node = List[Int](length=len(self._nodes), fill=-1)
        var last_edge = List[Int](length=len(self._nodes), fill=-1)
        var scratch_start = self._cursor
        for reverse in range(root + 1):  # driver-loop: over graph nodes, reverse creation order
            var i = root - reverse
            if not active[i]:
                continue
            var n = self._nodes[i]
            if n.op == LEAF:
                continue
            self._cursor = scratch_start
            comptime if STEP_LAZY_GRADIENTS:
                # lane w1200b: the node walked before this one has run its own backward, and every reader of it ran
                # before it (last node first): nothing reads its gradient again, and its buffer goes back once its last
                # holder let go. Done here, before this node takes anything, so that a buffer a node lends during its
                # own backward is counted before the node lets go of it
                if lazy_walk:
                    if self._lazy_last >= 0:
                        self._lazy_release(self._lazy_last)
                    self._lazy_last = i
            # Destinations: the parent's own grad for a first contribution,
            # scratch for a later one (and, for a custom rule, for an input
            # that needs no gradient: the rule writes every destination).
            var first = List[Bool](length=n.count, fill=False)
            var total = List[Bool](length=n.count, fill=False)
            # AUTOGRAD_GRAD_ALIAS: the operand borrowed n's gradient (no VJP launch)
            var borrowed = List[Bool](length=n.count, fill=False)
            # EMBEDDING: the table's gradient already holds a value (the fold continues from it)
            var emb_carry = False
            var contributions = List[FP]()
            for edge in range(n.count):  # driver-loop: over node inputs
                var parent = self._parents[n.start + edge]
                var p = self._nodes[parent]
                if p.requires_grad and n.op == EMBEDDING:
                    # the scatter-add writes the table's whole gradient in
                    # place: from +0.0 for a first contribution, else
                    # continuing from the held value (Tape.embedding)
                    emb_carry = touched[parent]
                    comptime if STEP_LAZY_GRADIENTS:
                        # lane w1200b: the table's first contribution, where its buffer is this walk's to take
                        if lazy_walk and not touched[parent] and self._lazy_node(p):
                            var taken_whole = self._lazy_take(ex, parent, p.rows * p.cols, scratch_start)
                            self._nodes[parent].grad = taken_whole
                            p = self._nodes[parent]
                    first[edge] = True
                    total[edge] = True
                    touched[parent] = True
                    contributions.append(p.grad)
                elif p.requires_grad and n.op >= CUSTOM and rules.writes_total(n.op - CUSTOM, n.saved, edge):
                    # the rule writes this input's whole gradient in place
                    comptime if STEP_LAZY_GRADIENTS:
                        # lane w1200b: as above (an input no consumer wrote yet has no buffer until now)
                        if lazy_walk and not touched[parent] and self._lazy_node(p):
                            var taken_whole = self._lazy_take(ex, parent, p.rows * p.cols, scratch_start)
                            self._nodes[parent].grad = taken_whole
                            p = self._nodes[parent]
                    first[edge] = True
                    total[edge] = True
                    touched[parent] = True
                    contributions.append(p.grad)
                elif p.requires_grad and not touched[parent]:
                    first[edge] = True
                    touched[parent] = True
                    if (n.op == RESHAPE and consumers[parent] == 1 and p.op != LEAF and p.op < CUSTOM
                            and p.op != LINEAR and not p.caller_grad):
                        # A reshape's only-consumed, tape-owned operand takes
                        # the reshape's gradient buffer as its own: the copy
                        # it replaces is a copy of bits, and no later write
                        # reaches either (one consumer; its backward never
                        # writes its own gradient, unlike LINEAR's act' in
                        # place). No launch.
                        self._nodes[parent].grad = n.grad
                        comptime if STEP_LAZY_GRADIENTS:
                            if lazy_walk:
                                self._lazy_lend(i, parent)  # lane w1200b: one more holder of n's buffer
                    elif (_passes_upstream(n, edge, p) and consumers[parent] == 1
                            and not n.caller_grad and self._borrows(p)):
                        # a same-shape add's operand (or a subtraction's
                        # left one) consumed only here takes the add's
                        # gradient buffer: its VJP is that word, flushed,
                        # and every reader loads through ld (ftz). No launch.
                        self._nodes[parent].grad = n.grad
                        borrowed[edge] = True
                        comptime if STEP_LAZY_GRADIENTS:
                            if lazy_walk:
                                self._lazy_lend(i, parent)  # lane w1200b: as above
                    else:
                        comptime if STEP_LAZY_GRADIENTS:
                            # lane w1200b: the first contribution of a node recorded without a gradient buffer: its
                            # buffer is taken here, where the walk wrote into the one taken at record time
                            if lazy_walk and self._lazy_node(p):
                                var taken_first = self._lazy_take(ex, parent, p.rows * p.cols, scratch_start)
                                self._nodes[parent].grad = taken_first
                        else:
                            pass
                    contributions.append(self._nodes[parent].grad)
                elif p.requires_grad and (n.op == RESHAPE or _passes_upstream(n, edge, p)):
                    # a reshape's VJP, and a same-shape add's, is its upstream
                    # gradient itself: add it straight from n.grad, no scratch
                    # and no VJP launch (ACCUMULATE flushes on load exactly as
                    # the add's VJP would have before storing)
                    contributions.append(n.grad)
                elif p.requires_grad or n.op >= CUSTOM:
                    contributions.append(self._alloc(ex, p.rows * p.cols))
                else:
                    contributions.append(dummy_ptr())
            # A linear node's dL/dZ: the pre-activation seed at the root, its
            # gradient when a consumer already applied act', else formed here.
            var dz = n.grad
            if n.op == LINEAR:
                if i == root and preact:
                    dz = seed
                elif not n.grad_preact:
                    dz = self._linear_dz(ex, i)
            if n.op >= CUSTOM:
                var inputs = List[FP]()
                var rows = List[Int]()
                var cols = List[Int]()
                for edge in range(n.count):  # driver-loop: over node inputs
                    var p = self._nodes[self._parents[n.start + edge]]
                    inputs.append(p.value)
                    rows.append(p.rows)
                    cols.append(p.cols)
                    # BackwardRules receive distinct destinations, zeroed
                    # unless the rule overwrites (or ignores) that one, or
                    # writes the input's whole gradient there (writes_total:
                    # it may already hold other consumers' terms).
                    if not total[edge] and rules.zeroed_destination(n.op - CUSTOM, n.saved, edge):
                        _fill(ex, contributions[edge], p.rows * p.cols)
                rules.apply(ex, n.op - CUSTOM, n.saved, n.value, n.grad, inputs, contributions, rows, cols)
            # AUTOGRAD_PAIR: the edges a paired launch already wrote
            var paired = List[Bool](length=n.count, fill=False)
            # a matmul that read a transpose view through strides keeps
            # its two GEMMs (the paired launch reads dense operands)
            if n.op == LINEAR or (n.op == MATMUL and n.saved.i0 == 0 and n.saved.i1 == 0):
                self._pair_backward(ex, n, dz, contributions, first, consumers, paired)
            for edge in range(n.count):  # driver-loop: over node inputs
                var parent = self._parents[n.start + edge]
                var p = self._nodes[parent]
                if not p.requires_grad:
                    continue
                # contribution is p.grad itself for a first contribution
                # (every body below, including _binary_vjp's blocked fold,
                # then writes the parent's gradient directly), else scratch.
                var contribution = contributions[edge]
                if n.op == RESHAPE:
                    # (no copy when the operand took this buffer above)
                    if first[edge] and Int(contribution) != Int(n.grad):
                        _copy(ex, contribution, n.grad, p.rows * p.cols)
                elif not first[edge] and _passes_upstream(n, edge, p):
                    pass  # the accumulate below adds n.grad itself
                elif borrowed[edge] or paired[edge]:
                    pass  # the operand holds n's gradient itself / the paired launch wrote it
                elif n.op < CUSTOM:
                    if n.op == LINEAR:
                        # AUTOGRAD_PASS3_DB: with a bias, a divisor and both
                        # parameter gradients wanted, db rides in dW's launch
                        var fuse_db = (n.count == 3 and n.saved.i1 == 1 and n.saved.f1 > 0
                                   and self._nodes[self._parents[n.start + 1]].requires_grad
                                   and self._nodes[self._parents[n.start + 2]].requires_grad)
                        var db_dst = contributions[2] if fuse_db else dummy_ptr()
                        self._linear_vjp(ex, n, edge, contribution, first[edge], dz, consumers, db_dst, fuse_db)
                    elif n.op == MATMUL:
                        var left = self._nodes[self._parents[n.start]]
                        var right = self._nodes[self._parents[n.start + 1]]
                        if n.saved.i6 == 1:
                            # AUTOGRAD_TRANSPOSE_VIEW: the forward's buffers and
                            # strides (saved by matmul); dense operands give the
                            # arguments below exactly
                            if edge == 0:
                                # dX = G @ Y^T: Y^T(k, n) = Y(n, k)
                                _gemm(ex, contribution, n.grad, n.saved.p1, left.rows, left.cols, right.cols,
                                      right.cols, 1, n.saved.i5, n.saved.i4)
                            else:
                                # dY = X^T @ G: X^T(m, k) = X(k, m)
                                _gemm(ex, contribution, n.saved.p0, n.grad, right.rows, right.cols, left.rows,
                                      n.saved.i3, n.saved.i2, right.cols, 1)
                        elif edge == 0:
                            _gemm(ex, contribution, n.grad, right.value, left.rows, left.cols, right.cols,
                                  right.cols, 1, 1, right.cols)
                        else:
                            _gemm(ex, contribution, left.value, n.grad, right.rows, right.cols, left.rows,
                                  1, left.cols, right.cols, 1)
                    elif n.op <= DIVIDE:
                        self._binary_vjp(ex, n, edge, contribution, p.rows, p.cols)
                    elif n.op == TRANSPOSE:
                        # n is (p.cols, p.rows); its upstream transposes back.
                        _transpose(ex, contribution, n.grad, n.rows, n.cols)
                    elif n.op == PERMUTE_N:
                        # lane ag-rankn-core: the upstream read through the
                        # inverse permutation (saved.p1, a view record over
                        # p's shape) into p's gradient; every word written once
                        rn_copy_strided(ex, contribution, n.grad, 0, n.saved.p1, 0, p.rows * p.cols)
                    elif n.op == REDUCE:
                        var a = Args()
                        a.p0 = n.grad
                        a.p1 = contribution
                        a.i0 = n.saved.i0
                        a.i2 = p.cols
                        a.f0 = n.saved.f0
                        ex.launch[OP_AG_REDUCE_VJP](a, p.rows * p.cols)
                    elif n.op == DROPOUT:
                        # The mask is re-derived from the saved (seed,
                        # counter) slots, never stored (autograd/data_ops.mojo).
                        var a = n.saved
                        a.p0 = n.grad
                        a.p1 = contribution
                        ex.launch[OP_AG_DROPOUT_VJP](a, p.rows * p.cols)
                    elif n.op == LOSS_ELEM:
                        var a = Args()
                        a.p0 = self._nodes[self._parents[n.start]].value
                        a.p1 = self._nodes[self._parents[n.start + 1]].value
                        a.p2 = n.grad
                        a.p3 = contribution
                        a.i0 = n.saved.i0
                        a.i8 = edge
                        a.f0 = n.saved.f0
                        ls_launch_vjp(ex, n.saved.i0, edge, a, p.rows * p.cols)
                    elif n.op == LOSS_REDUCED:
                        # loss_reduced: REDUCE_VJP's word in a register, then
                        # the terms' VJP body (autograd/fold_ops.mojo)
                        var a = Args()
                        a.p0 = self._nodes[self._parents[n.start]].value
                        a.p1 = self._nodes[self._parents[n.start + 1]].value
                        a.p2 = n.grad
                        a.p3 = contribution
                        a.i0 = n.saved.i0
                        a.i8 = edge
                        a.f0 = n.saved.f0
                        a.f1 = n.saved.f1
                        ls_launch_fold_vjp(ex, n.saved.i0, edge, a, p.rows * p.cols)
                    elif n.op == LOSS_CE:
                        # only the logits (edge 0): the codes never require a gradient
                        var a = Args()
                        a.p0 = p.value
                        a.p1 = self._nodes[self._parents[n.start + 1]].value
                        a.p2 = n.grad
                        a.p3 = contribution
                        a.i1 = p.cols
                        if n.saved.i7 == 1:
                            # cross_entropy_classes (one compare of a saved word per node and backward): the kept
                            # rows' (softmax - onehot) * g in one launch, +0.0 on ignored rows
                            a.p4 = n.saved.p0
                            a.p5 = n.saved.p1
                            a.i7 = n.saved.i0
                            if n.saved.i1 == 1:
                                ex.launch[OP_LS_CE_KEPT_WVJP](a, p.rows)
                            else:
                                ex.launch[OP_LS_CE_KEPT_VJP](a, p.rows)
                        else:
                            ex.launch[OP_LS_CE_VJP](a, p.rows)
                    elif n.op == LOSS_SCE:
                        # the logits only (edge 0), in one launch: the mean's
                        # factor rides in the row body (autograd/pass1_ops.mojo)
                        var a = Args()
                        a.p0 = p.value
                        a.p1 = self._nodes[self._parents[n.start + 1]].value
                        a.p2 = n.grad
                        a.p3 = contribution
                        a.i1 = p.cols
                        a.f0 = n.saved.f0
                        ex.launch[OP_P1_SCE_VJP](a, p.rows)
                    elif n.op == EMBEDDING:
                        # the run-sorted scatter-add (autograd/embedding_ops.mojo);
                        # its run scratch is this node's backward scratch
                        var e_n = n.saved.i0
                        var e_vocab = n.saved.i1
                        var e_plan = embedding_plan(n.saved.i4, e_vocab, e_n)
                        var e_begin = self._alloc(ex, e_vocab + 1)
                        var e_perm = self._alloc(ex, embedding_perm_words(e_plan, e_n))
                        var e_keys = dummy_ptr()
                        if e_plan == AG_EMB_PLAN_SORT:
                            e_keys = self._alloc(ex, embedding_perm_words(e_plan, e_n))
                        embedding_backward_into(
                            ex, n.saved.p0, n.grad, contribution, e_n, e_vocab, n.saved.i2, n.saved.i3,
                            emb_carry, e_plan, e_begin, e_perm, e_keys, n.saved.i5 != 0,
                        )
                    elif n.op == EXPAND:
                        # lane ag-ho-core: the VJP of a broadcast copy is the
                        # blocked fold over the same axis, times its factor
                        # (a sum or mean's forward; autograd/higher_ops.mojo)
                        self._fold(ex, contribution, n.grad, n.rows, n.cols, n.saved.i0, n.saved.f0)
                    elif n.op == CLAMP:
                        # lane ag-ho-core: g where |x| < bound, else +0.0
                        var a = Args()
                        a.p0 = p.value
                        a.p2 = n.grad
                        a.p3 = contribution
                        a.f0 = n.saved.f0
                        ex.launch[OP_HO_CLAMP_VJP](a, p.rows * p.cols)
                    elif n.op == SOFTMAX or n.op == LOG_SOFTMAX:
                        var a = Args()
                        a.p0 = n.value
                        a.p1 = n.grad
                        a.p2 = contribution
                        a.i0 = 1 if n.op == LOG_SOFTMAX else 0
                        a.i1 = p.cols
                        ex.launch[OP_AG_SOFTMAX_VJP](a, p.rows)
                    elif n.op >= RELU and n.op <= SCALE:
                        var a = Args()
                        # lane w1009: relu's VJP is handed its RESULT where the kernel reads an "input" (the
                        # kernel tests the word against 0, and relu(x) > 0 exactly where x > 0: the same
                        # gradient words), as PyTorch saves relu's result; log reads its input (`_vjp_needs`).
                        # The compares are `unary_vjp_reads_input`'s own two (relu, then log), as before that lane:
                        # relu's arm takes the node's value, a word of the node already held, where it took its
                        # parent's; no test is made for it
                        if n.op == RELU:
                            a.p0 = n.value
                        elif unary_vjp_reads_input(n.op):
                            a.p0 = p.value
                        if unary_vjp_reads_output(n.op):
                            a.p1 = n.value
                        a.p2 = n.grad
                        a.p3 = contribution
                        a.i0 = n.op
                        a.f0 = n.saved.f0
                        ex.launch[OP_AG_UNARY_VJP](a, p.rows * p.cols)
                    else:
                        # refused before any launch above; kept as the fence
                        raise Error("autograd: no backward rule for operation kind " + String(n.op))
                # a writes_total edge owns the input's whole gradient: it may
                # follow other consumers' (in the same decreasing order)
                if last_node[parent] >= 0 and ((first[edge] and not total[edge]) or not (
                    i < last_node[parent] or (i == last_node[parent] and edge > last_edge[parent])
                )):
                    raise Error("autograd: gradient contributions applied out of the canonical order")
                last_node[parent] = i
                last_edge[parent] = edge
                if not first[edge]:
                    if wide_walk and wide[parent]:
                        # (lane w1453: two float64 adjoints added as float64 numbers; the float32 form's place and order)
                        _accumulate_wide(ex, p.grad, contribution, p.rows * p.cols)
                    else:
                        _accumulate(ex, p.grad, contribution, p.rows * p.cols)
        self._cursor = scratch_start
        for i in range(len(self._nodes)):  # driver-loop: over graph nodes
            var n = self._nodes[i]
            if not n.requires_grad:
                continue
            comptime if STEP_LAZY_GRADIENTS:
                # lane w1200b: a node whose gradient lay in a buffer this walk took (its own, or one it borrowed) keeps
                # none: `gradient` refuses it, as it refuses an intermediate no path reached
                if lazy_walk and (self._lazy_node(n) or self._lazy_owner[i] != -1):
                    self._nodes[i].grad = n.own_grad
                    self._nodes[i].grad_ready = False
                    continue
            if touched[i]:
                self._nodes[i].grad_ready = True
            elif n.op == LEAF:
                # unreached differentiable leaf: its gradient is zero
                _fill(ex, n.grad, n.rows * n.cols)
                self._nodes[i].grad_ready = True
        if preact:
            # the root's gradient buffer was never written: the seed was used
            self._nodes[root].grad_ready = False
        comptime if STEP_LAZY_GRADIENTS:
            if lazy_walk:
                self._lazy_end()  # lane w1200b: the slots where the walk found them
