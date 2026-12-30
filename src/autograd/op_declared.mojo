# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT AN OPERATION OF A CAPTURED PROGRAM DECLARES TO THE PLANNER (lane w1122, 2026-12-30; docs/ARCHITECTURE.md,
"Composition": "The planner works from what each operation DECLARES ..., not from the operation's implementation";
AGENTS.md "Where a body lives": "The planner reads what an operation declares").

One description per operation code a program may hold (autograd/ops_api.mojo OPS_*; autograd/program.mojo, the codes
of a record): its FAMILY and the PROPERTIES a rewrite of the recorded graph relies on. The graph passes
(autograd/program_optimize.mojo) read these two words of a node and its recorded argument words, and nothing of an
operation's kernels, rules or session code: a pass that needs a property no word here states is not written until the
word is. Before this file the passes named operations by bare numbers (6, 13, 14, 33, 34, 71) and a range test of the
codes (autograd/program_tools.mojo `_cse_safe`, deleted): the same sets, stated here once, by name.

THE PROPERTIES (bits of `op_declares`):
  OPD_REPEATABLE      the same input words and the same argument words give the same output words, and the operation
                      reads and writes nothing else: no draw, no carried state, no caller memory, and its output is
                      storage of its own. Two such nodes of one program with the same inputs and words are ONE node
                      (exact duplicate elimination). NOT declared by: dropout and randperm (a draw); detach and copy
                      (their output's storage is their meaning); every operation above OPD_TENSOR_LAST until its own
                      row says so (layers with state, scans, function nodes, samplers: each needs its own reading).
  OPD_SHAPE_WORDS     no arithmetic, and the integer words ARE the output's shape (reshape: rows, cols; the rank-N
                      reshape: a mode word, then the dims). Two in a chain with the same element count are the last one.
  OPD_AXIS_WORDS      no arithmetic, and the integer words are an order of the axes (transpose: none, the last two;
                      permute: a mode word, then the axes or the two swapped). Two in a chain compose into one.
  OPD_EXPANDS         no arithmetic: every output word is a copy of an input word, more outputs than inputs (expand).
  OPD_WORD_MAP        with ONE operand, an elementwise map that commutes with a copy of words, signed zeros, NaN payloads
                      and subnormals included: output word t is a function of input word t and of the node's own argument
                      words, and of nothing else (no second operand, no position, no neighbour). Such a map may run
                      before an expansion of its input instead of after it, on fewer words
                      (autograd/program_optimize.mojo `_hoist_word_maps` states the proof). DECLARED WITH THE READING OF
                      EACH KERNEL (lane w1130):
                        relu, sigmoid, tanh, exp, log, sqrt, scale (6..12): one body, autograd/ops.mojo
                        `op_ag_unary_fwd`, st(y, t, _unary(kind, ld(x, t), factor)), and its four-element form, the same
                        scalar function a lane;
                        erf, gelu, softplus, silu, leaky_relu, elu, hard_sigmoid, hard_swish, clip, abs, floor, ceil,
                        round, sin, cos, sign, reciprocal (48..64), pow with a number for its exponent (65 of one
                        operand) and logical_not (70 of one operand): one body, autograd/import_ops.mojo
                        `op_imp_unary_fwd`, st(y, t, imp_unary_value(kind, ld(x, t), f0, f1)).
                      The operations of two operands under 65 and 70 are no map of one input: the pass asks for one
                      operand. cumsum (75) keeps the shape too and is NOT a map: its word depends on its position.

WHAT A NODE'S VALUE LIVES IN (`op_lifetime`, lane w1130; the memory plan, autograd/program_optimize.mojo
`program_placement`, reads it): when may the storage of an operand be taken by a later node?
  OPL_OWN         once the operation has run (its launches are queued), nothing reads its operands through it again, and
                  its value and its scratch are storage of its own. An operand's storage is free after its last such
                  reader.
  OPL_SHARES      its value may be, or may later be filled from, an operand's words (a transpose and a permute are
                  pending views read through strides, a reshape and a detach share the buffer, a narrow and an expansion
                  keep where they were read from), or this file does not say that it is not. Its operands live as long
                  as its value does. The safe answer for an operation that only computes: it holds storage longer, never
                  less long than it must.
  OPL_UNDECLARED  the operation may keep an operand (a class loss's codes are searched at the next read-back), may write
                  one in place (a step's state, an embedding with max_norm, a function's INOUT array), or carries state:
                  its operands and its value keep their storage to the end of the run, and so does every node that reads
                  an operand it may write.
The answer is a declaration about the operation, with the operand count and the presence of floating-point words the two
things of the node it may depend on (a concatenation of ONE tensor is that tensor; an embedding with two floats has a
max_norm).

THE FAMILY (`op_family`, `op_family_name`): which unit owns the operation's mathematics (docs/ARCHITECTURE.md, "Where a
thing lives"). A rewrite that joins two operations into one kernel depends on the families of both, and on nothing
else: a fusion across families is a decision to state (docs/ARCHITECTURE.md: "A fused kernel depends on the
operations fused into it and on nothing else"), never a by-product of two codes being neighbours. Program.inspect
writes the family of each node.

WHERE THE OTHER DECLARED PROPERTIES OF AN OPERATION LIVE (one home each; ~/mojolearn-evidence/w1122/planner.md, part B):
  its name                         autograd/program_tools.mojo `program_op_name`
  whether a program may hold it    autograd/program.mojo `program_refuses_node`, PROGRAM_MAX_CODE
  its last integer is a random key autograd/program_replay_metadata.mojo `program_node_random`
  its result holds int32 words     autograd/ops_api.mojo `OpsSession._result_int_words`
  it has a derivative, and what its backward reads of its inputs
                                   the rule sets (autograd/tape.mojo `BackwardRules.supports`, `.reads`,
                                   `.zeroed_destination`, `.writes_total`), each beside its operation
  a public function's node: where it reads and writes its arrays, what it answers, its derivative rule
                                   the function's own schema, asked through the C front (autograd/function_node.mojo
                                   `FnPlan`: device_reads, special, rule)
  an estimator's node and a chain's step: what it reads on the device, where it leaves its answer
                                   the member's mask and its state's answer (core/member_abi.mojo MEMBER_CAN_X_CSR,
                                   MEMBER_DEVICE_DST_*; core/member_device_io.mojo `member_device_x`, `member_device_dst`;
                                   autograd/member_node.mojo `member_reads_device`)

CARE: every function here is asked once per node when a plan is built or inspected, never per run and never per
element. A leaf: no import. State: none."""

#: the properties (module note)
comptime OPD_REPEATABLE = 1
comptime OPD_SHAPE_WORDS = 2
comptime OPD_AXIS_WORDS = 4
comptime OPD_EXPANDS = 8
comptime OPD_WORD_MAP = 16

#: the operations whose recorded integer words a pass decodes (autograd/ops_api.mojo OPS_RELU, OPS_TRANSPOSE,
#: OPS_RESHAPE, OPS_RESHAPE_N, OPS_PERMUTE, OPS_EXPAND: the same numbers; that file's are the session's dispatch, these
#: the planner's, so that the planner compiles no session). The layout of each one's words is stated where it is read
comptime OPC_RELU = 6
comptime OPC_TRANSPOSE = 13
comptime OPC_RESHAPE = 14
comptime OPC_RESHAPE_N = 33
comptime OPC_PERMUTE = 34
comptime OPC_EXPAND = 71
#: the last code of the session's own tensor operations (autograd/ops_api.mojo OPS_IMP_LAST, OPS_INDEX)
comptime OPD_TENSOR_LAST = 76

#: `op_lifetime` (module note)
comptime OPL_UNDECLARED = 0
comptime OPL_OWN = 1
comptime OPL_SHARES = 2

#: the families (docs/ARCHITECTURE.md, "The shape": the family units, and the shared core's own tensor operations)
comptime OPF_UNKNOWN = 0
comptime OPF_TENSOR = 1      # elementwise maps, products, reductions, layout: the session's own operations
comptime OPF_NEURAL = 2      # layers, blocks, losses, embeddings, recurrent and attention steps, scatter and segments
comptime OPF_CONTROL = 3     # a scan over a captured cell, a checkpointed segment, a custom operation
comptime OPF_STATISTICS = 4  # the special functions, the count likelihoods and their samplers
comptime OPF_SIGNAL = 5      # the Fourier operations
comptime OPF_GRAPH = 6       # message passing over edges
comptime OPF_FUNCTION = 7    # a public function or an estimator as a node: the family is its own, by its path
comptime OPF_RULE = 8        # operations a derivative rule's own program holds (row, pair and wide adjoints)


@always_inline
def op_declares(code: Int) -> Int:
    """The properties operation `code` declares (OPD_* bits; module note). 0 for a code that declares none."""
    var word = 0
    # (the set autograd/program_tools.mojo `_cse_safe` held, lane GRAPH_STRUCTURAL_20261020: the session's own tensor
    # operations, less the two that draw, 21 dropout and 23 randperm, the two whose output's storage is their meaning,
    # 29 detach and 31 copy, and the reserved code 47)
    if code > 0 and code <= OPD_TENSOR_LAST and code != 21 and code != 23 and code != 29 and code != 31 and code != 47:
        word |= OPD_REPEATABLE
    if code == OPC_RESHAPE or code == OPC_RESHAPE_N:
        word |= OPD_SHAPE_WORDS
    elif code == OPC_TRANSPOSE or code == OPC_PERMUTE:
        word |= OPD_AXIS_WORDS
    elif code == OPC_EXPAND:
        word |= OPD_EXPANDS
    elif (code >= OPC_RELU and code <= 12) or (code >= 48 and code <= 65) or code == 70:
        word |= OPD_WORD_MAP  # (the one-operand form alone; the kernels read are listed in the module note)
    return word


def op_lifetime(code: Int, operands: Int, floats: Int) -> Int:
    """How long operation `code`, of `operands` operands and `floats` floating-point words, needs its operands' storage
    (OPL_*; module note). Read, for each OPL_OWN, in its forward: every output is `Tape._alloc` or `Tape.reserve`
    storage, and a pending view it makes on the way is of its own words."""
    if code <= 0 or code == 28 or code == 47:
        return OPL_UNDECLARED  # 28: cross_entropy, whose codes the deferred check reads again
    if (code == OPC_TRANSPOSE or code == OPC_RESHAPE or code == OPC_RESHAPE_N or code == OPC_PERMUTE or code == 29
            or code == 40 or code == OPC_EXPAND):
        return OPL_SHARES
    if code == 32:  # embedding: two floats are max_norm and its norm, which rescale the table in place
        return OPL_OWN if floats == 0 else OPL_UNDECLARED
    if code == 39:  # concat
        return OPL_OWN if operands > 1 else OPL_SHARES
    if code >= 44 and code <= 46:
        return OPL_SHARES  # the convolution and the two pools: as the layers below
    if code <= OPD_TENSOR_LAST:
        return OPL_OWN
    if code >= 77 and code <= 80:
        return OPL_OWN  # rms_norm, rotary, the transformer's projection and softmax
    # Sequential's layers that are handed the tape, the executor and their operands and nothing of the session: the
    # convolutions (130..135), the pools (140..149), resampling and padding (150..155), group norm, prelu, mish, attention
    # and the positional encoding (161, 163..166), sequence_mask, topk, gather, logsumexp and flip (180..183, 189). They
    # keep nothing and write no operand; whether one answers an operand's own words is not said. Batch and instance norm
    # (160, 162) write the running statistics; the losses with codes, the scans and the rest stay undeclared.
    if ((code >= 130 and code <= 135) or (code >= 140 and code <= 155) or code == 161 or (code >= 163 and code <= 166)
            or (code >= 180 and code <= 183) or code == 189):
        return OPL_SHARES
    return OPL_UNDECLARED


def op_family(code: Int) -> Int:
    """The family that owns operation `code` (OPF_*; module note). The ranges are the ones the codes were given in
    (autograd/program.mojo, the note of PROGRAM_MAX_CODE; autograd/program_tools.mojo `program_op_name`)."""
    if code <= 0:
        return OPF_UNKNOWN
    if code <= OPD_TENSOR_LAST:
        # the layers, the draws and the losses that took codes among the first tensor operations
        if (code == 19 or code == 20 or code == 21 or code == 23 or (code >= 24 and code <= 28) or code == 32
                or (code >= 44 and code <= 46)):
            return OPF_NEURAL
        if code == 47:
            return OPF_UNKNOWN
        return OPF_TENSOR
    if code == 118 or code == 119 or code == 120 or code == 126:
        return OPF_CONTROL
    if code <= 191:
        return OPF_NEURAL  # 77..95 blocks and steps, 113..117 scatter and segments, 122 attention, 130..191 layers
    if code >= 240 and code <= 249:
        return OPF_STATISTICS
    if code == 250 or code == 251:
        return OPF_NEURAL  # non-maximum suppression and its count
    if code >= 260 and code <= 269:
        return OPF_SIGNAL
    if code >= 300 and code <= 309:
        return OPF_GRAPH
    if code == 310 or code == 311:
        return OPF_FUNCTION
    if code >= 312 and code <= 314:
        return OPF_RULE
    return OPF_UNKNOWN


def op_family_name(family: Int) -> String:
    """The family's word in a report (Program.inspect)."""
    if family == OPF_TENSOR:
        return String("tensor")
    if family == OPF_NEURAL:
        return String("neural")
    if family == OPF_CONTROL:
        return String("control")
    if family == OPF_STATISTICS:
        return String("statistics")
    if family == OPF_SIGNAL:
        return String("signal")
    if family == OPF_GRAPH:
        return String("graph")
    if family == OPF_FUNCTION:
        return String("function")
    if family == OPF_RULE:
        return String("rule")
    return String("unknown")
