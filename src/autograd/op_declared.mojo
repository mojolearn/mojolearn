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
                  reader. It writes no operand.
  OPL_SHARES      its value may be, or may later be filled from, an operand's words (a transpose and a permute are
                  pending views read through strides, a reshape and a detach share the buffer, an expansion that repeats
                  nothing is its operand reshaped), or this file does not say that it is not. Its operands live as long
                  as its value does. The safe answer for an operation that only computes: it holds storage longer, never
                  less long than it must. It writes no operand.
  OPL_KEEPS       an operand is read again after the operation has run (a class loss's codes are searched at the next
                  read-back): its operands and its value keep their storage to the end of the run. It writes no operand.
  OPL_UNDECLARED  the operation may write an operand in place (a step's state, an embedding with max_norm, a function's
                  INOUT array), carries state, or was not read: its operands and its value keep their storage to the end
                  of the run, and NO value of the program gives its storage back before the last such operation has run.
                  THE REASON FOR THE SECOND HALF (lane w1130a): an in-place write finds the views of the written tensor,
                  and what the tensor is a view of, by the ADDRESSES of the graph's nodes (autograd/tape.mojo
                  `_write_chain`, `_holder`, `_bump`); a node whose value died would answer for the value that took its
                  storage, and the write would be carried into words that are another value's by then. No pass merges two
                  nodes across such an operation, nor rewrites a value it may write (`program_optimize.mojo`
                  `_written_values`).
The answer is a declaration about the operation, with three things of the node it may depend on: the operand count (a
concatenation of ONE tensor is that tensor), the number of floating-point words (an embedding with two has a max_norm)
and the first integer word (a batch norm's and an instance norm's "training", which alone updates the running statistics).
THE OPERATIONS THAT STAY OPL_UNDECLARED, AND WHY:
  81..86, 280..282            the block steps, the token picks and the beam: they write their state operand in place
  89                          fixed15's head: its weights are planes adopted by address
  88, 90, 91, 93, 94, 190, 191 the tuned blocks (small MLP, CNN, byte embedding) and the recurrent layers: composite
                              forwards over several modules, not read
  118, 119, 120, 126          a scan, a checkpointed segment, a custom operation: they run a program of their own, which may
                              hold any operation of this list
  160, 162 in training        the running statistics are written in place (301, message passing with a batch norm, too)
  171..174, 184..186, 264     the CTC loss, the state-space scans, the soft-target losses, the spectral block: composite
                              forwards, not read
  300..302                    message passing: 301 as above, the others not read
  310, 311                    a public function or an estimator and one more output of its call: it may write an INOUT
                              array, answer an operand itself, and lend an operand to a store. An answer it leaves on
                              the device (an estimator's: core/member_device_io.mojo `MemberAnswer`) is words of its
                              RESULT, never a slot of the tape's, so no placement can hand them on: they live until the
                              graph is reset, which its last reader precedes

THE FAMILY (`op_family`, `op_family_name`): which unit owns the operation's mathematics (docs/ARCHITECTURE.md, "Where a
thing lives"). A rewrite that joins two operations into one kernel depends on the families of both, and on nothing
else: a fusion across families is a decision to state (docs/ARCHITECTURE.md: "A fused kernel depends on the
operations fused into it and on nothing else"), never a by-product of two codes being neighbours. Program.inspect
writes the family of each node.

WHERE THE OTHER DECLARED PROPERTIES OF AN OPERATION LIVE (one home each; ~/mojolearn-evidence/w1122/planner.md, part B):
  its name                         autograd/program_tools.mojo `program_op_name`
  whether a program may hold it    autograd/program.mojo `program_refuses_node`, PROGRAM_MAX_CODE
  it uses randomness: its last integer is a random key
                                   autograd/program_random.mojo `program_node_random`; its stream is its ORDER among the
                                   program's random operations (autograd/program_replay_metadata.mojo), never its node index,
                                   so a rewrite that keeps every random operation, in order, changes no drawn number
  its result holds int32 words     `op_result_ints`, below; a session asks it with its inputs' own kinds (autograd/
                                   ops_api.mojo `OpsSession._result_int_words`)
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
#: and those whose result keeps the kind of its inputs' words, or picks its own (`op_result_ints`)
comptime OPC_DETACH = 29
comptime OPC_COPY = 31
comptime OPC_EMBEDDING = 32
comptime OPC_CONCAT = 39
comptime OPC_NARROW = 40
comptime OPC_TAKE = 41
comptime OPC_WHERE = 68
comptime OPC_ARGMAX = 72
comptime OPC_PAD = 73
comptime OPC_INDEX = 76
#: the last code of the session's own tensor operations (autograd/ops_api.mojo OPS_IMP_LAST, OPS_INDEX)
comptime OPD_TENSOR_LAST = 76

#: `op_lifetime` (module note)
comptime OPL_UNDECLARED = 0
comptime OPL_OWN = 1
comptime OPL_SHARES = 2
comptime OPL_KEEPS = 3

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


def op_is_view(code: Int, operands: Int) -> Bool:
    """Whether the value of operation `code` is a VIEW of its first operand as PyTorch has it, however the tape keeps it: an
    in-place write of either is the other's (autograd/tape.mojo `written_in_place`). transpose, both reshapes, detach,
    permute, a concatenation of one tensor, a narrow (kept as a copy) and an expansion (kept as a copy)."""
    return (code == OPC_TRANSPOSE or code == OPC_RESHAPE or code == OPC_RESHAPE_N or code == OPC_PERMUTE or code == 29
            or code == 40 or code == OPC_EXPAND or (code == 39 and operands == 1))


def op_lifetime(code: Int, operands: Int, floats: Int, first: Int) -> Int:
    """How long operation `code`, of `operands` operands and `floats` floating-point words, `first` its first integer word
    (0: it has none), needs its operands' storage (OPL_*; module note). Read, for each OPL_OWN, in its forward: every output
    is `Tape._alloc` or `Tape.reserve` storage, and a pending view it makes on the way is of its own words."""
    if code <= 0 or code == 47:
        return OPL_UNDECLARED  # (no operation)
    if code == 28 or code == 87 or code == 95 or code == 168 or code == 175:
        # the class losses (cross_entropy, the language model's head, a weighted loss, nll_loss, cross_entropy's general
        # form): the deferred check reads their codes again
        return OPL_KEEPS
    if (code == OPC_TRANSPOSE or code == OPC_RESHAPE or code == OPC_RESHAPE_N or code == OPC_PERMUTE or code == 29
            or code == OPC_EXPAND):
        return OPL_SHARES  # (40, a narrow, is a copy: only an in-place write of either side reads the other again)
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
    # scatter and segments (113..117), attention over q, k, v (122), sequence_mask, topk, gather, logsumexp and
    # embedding_bag's ids (180..183, 187), the special functions, likelihoods and draws (240..248), non-maximum
    # suppression (250, 251), the transforms and their adjoints (260..263, 265..268), the row and pair adjoints (312, 313):
    # each answers storage it reserved
    if ((code >= 113 and code <= 117) or code == 122 or (code >= 180 and code <= 183) or code == 187
            or (code >= 240 and code <= 248) or code == 250 or code == 251 or (code >= 260 and code <= 263)
            or (code >= 265 and code <= 268) or code == 312 or code == 313):
        return OPL_OWN
    if code == 160 or code == 162:  # batch norm, instance norm: `first` 1 updates the running statistics in place
        return OPL_UNDECLARED if first == 1 else OPL_SHARES
    # Sequential's layers that are handed the tape, the executor and their operands and nothing of the session: the
    # convolutions (130..135), the pools (140..149), resampling and padding (150..155), group norm, prelu, mish, attention
    # and the positional encoding (161, 163..166), the elementwise losses (167 smooth_l1, 169 kl_div, 170 binary
    # cross-entropy) and flip (189). They keep nothing and write no operand; whether one answers an operand's own words is
    # not said. 314, the wide operation, may answer the field an earlier function kept beside its operand.
    if ((code >= 130 and code <= 135) or (code >= 140 and code <= 155) or code == 161 or (code >= 163 and code <= 167)
            or code == 169 or code == 170 or code == 189 or code == 314):
        return OPL_SHARES
    return OPL_UNDECLARED


#: whether an operation's result holds int32 words (`op_result_ints`): no; yes; when the inputs the answer names do
comptime OPR_FLOATS = 0
comptime OPR_INTS = 1
comptime OPR_AS_FIRST = 2         # as its first input does
comptime OPR_AS_ALL = 3           # when every input does (concat: a float among them converts the rest)
comptime OPR_AS_LAST_TWO = 4      # when its second and third inputs both do (where: the condition's kind is not asked)


@always_inline
def op_result_ints(code: Int, picked: Int) -> Int:
    """Whether operation `code` answers int32 words (OPR_*; lane w1131): what the session records of a result
    (autograd/ops_api.mojo `_result_int_words`) and what a loop's admission reads of a state its body answers
    (autograd/program_control.mojo, program_control_grad.mojo). `picked`: the third of the node's recorded integers, 0 for
    an operation with fewer: argmax's word for its representation (0: int32, else float32), read of argmax alone. The
    other operations that carry words on neither read nor convert them: they answer what they were given."""
    if code == OPC_ARGMAX:
        return OPR_INTS if picked == 0 else OPR_FLOATS
    if code == OPC_CONCAT:
        return OPR_AS_ALL
    if code == OPC_WHERE:
        return OPR_AS_LAST_TWO
    if (code == OPC_TRANSPOSE or code == OPC_RESHAPE or code == OPC_DETACH or code == OPC_COPY or code == OPC_EMBEDDING
            or code == OPC_RESHAPE_N or code == OPC_PERMUTE or code == OPC_NARROW or code == OPC_TAKE or code == OPC_EXPAND
            or code == OPC_PAD or code == OPC_INDEX):
        return OPR_AS_FIRST
    return OPR_FLOATS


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
