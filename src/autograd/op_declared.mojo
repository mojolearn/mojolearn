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
  OPD_CHAIN_PAIR      with TWO operands, an elementwise operation whose output word t is b(F(x[i(t)]), F(y[j(t)])): F the
                      flush every kernel's load and store apply, b a scalar function of the two loaded words, i and j the
                      positions of word t in each operand (t itself for an operand of the output's shape; the row's or the
                      column's word, or the one word, for an operand that broadcasts). add, subtract, multiply, divide
                      (2..5): one body, autograd/ops.mojo `op_ag_bin_fwd`, st(z, t, _bin_value(kind, _x_at(a, t),
                      _y_at(a, t))), and its four-element form, the same scalar function a lane (lane w1176).

A STEP OF A CHAIN (`op_chain_step`, lane w1176; autograd/program_optimize.mojo `_fuse_chains` reads it and nothing of a
kernel). A run of elementwise operations, each reading the one before it, is ONE launch: operation OPC_CHAIN, whose
words hold the steps as they were recorded (THE CHAIN'S WORDS, below). An operation is a step when it declares
OPD_WORD_MAP with one operand or OPD_CHAIN_PAIR with two, AND its recorded words are ones the session admits (the counts
`_need` asks of it, gelu's and logical_not's kind word, clip's bounds in order: autograd/ops_api.mojo
`_op_run_tensors`, `_import_op`): a node whose words the session would refuse is left as it is, to be refused where it
was. With CHAIN_IMPORT_PAIRS (lane w1199; the default since lane w1251's judgment) the import family's pairs are steps too: pow of
two tensors, minimum, maximum, the comparisons and logical and / or (65, 66, 67, 69, 70 with two operands): one body,
autograd/import_ops.mojo `op_imp_bin_fwd`, st(z, t, imp_binary_value(kind, ld a, ld b)), a and b at word t's place in
each operand. NOT steps, and why: `where` (68) moves the picked word unflushed (int32 words pass through it), which a
register that holds flushed words cannot carry; dropout (21) draws. What the chain computes for such a step, word for word, and why it is the unfused operation's word:
~/mojolearn-evidence/w1176/fusion.md and autograd/import_ops.mojo THE CHAIN.

THE CHAIN'S WORDS (operation OPC_CHAIN). Operands: operand 0 is the value the first step reads (the REGISTER's first
word); the others are what the steps of two operands read beside the register, each named once. Integers:
  [0]   the number of steps, 2 .. CHAIN_MAX_STEPS (CHAIN_STEPS_MASK), plus CHAIN_THROUGH where the chain stands in the
        description of a TRAINING STEP (lane w1199): there, and nowhere else, the one launch may serve operands a
        gradient flows to, recorded as one node with one backward launch an operand (autograd/chain_api.mojo THE
        BACKWARD). A fit's step runs the first-order backward alone; a chain of any other description keeps the
        recorded steps for a differentiated operand, whose own nodes every kind of backward knows.
        The LAST step may be a reduction of the step before it (`op_chain_fold`, lane w1199: a sum or a mean): the
        count then includes it, after at most CHAIN_MAX_STEPS elementwise steps.
  then, a step: [its operation code, a0, a1, n, its n recorded integers, its count of recorded floats]
        a0, a1: where the step's first and second operand come from: CHAIN_REG the register (the step before it; for
        the first step, operand 0), j >= 0 the chain's operand j, CHAIN_NONE no second operand (a map).
Floats: every step's recorded floats, in step order. The steps are the recorded operations themselves, so the session
runs them one by one, through the doors they were recorded at, wherever the one launch does not serve the run's shapes
(autograd/ops_api.mojo `OpsSession._chain`): the answer is the same words either way.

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
  OPL_LENDS       A CALL of a public function that writes no operand and takes no state (lane w1251; `op_function_lifetime`
                  says which calls). ITS OPERANDS keep their storage to the end of the run: the call is lent them where
                  they lie, it may answer one itself or lend one to a store, one more output of the same call (code 311)
                  reads them again when its derivative's node is recorded (autograd/ops_api.mojo `_function_output`: the
                  node's edges are the call's inputs), and what the function's own launches read is not ordered with the
                  tape's queue by anything written here. ITS VALUE is storage of its own, as an OPL_OWN operation's: the
                  words a tape operation reads of it are a lazy leaf's buffer, an upload, or the copy its derivative's node
                  made, each a slot the call's own node took; an answer it leaves in its RESULT (the field a later CALL is
                  lent) is no slot of the tape's and no placement touches it. So the value's storage is free after its
                  last reader, by the readers' own declarations (a later call that reads it holds it to the run's end).
                  It writes no operand.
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
  127                         the pull of a program (lane w1418, autograd/program_pull.mojo): it replays the program it
                              holds, recorded, on leaves over its operands' own words, and its answer may be a view of
                              its cotangent's words; it declares nothing repeatable either (`op_declares`): no pass
                              merges, moves or drops one
  160, 162 in training        the running statistics are written in place (301, message passing with a batch norm, too)
  171..174, 184..186, 264     the CTC loss, the state-space scans, the soft-target losses, the spectral block: composite
                              forwards, not read
  300..302                    message passing: 301 as above, the others not read
  310, 311                    a public function or an estimator and one more output of its call: it may write an INOUT
                              array, answer an operand itself, and lend an operand to a store. An answer it leaves on
                              the device (an estimator's: core/member_device_io.mojo `MemberAnswer`) is words of its
                              RESULT, never a slot of the tape's, so no placement can hand them on: they live until the
                              graph is reset, which its last reader precedes. (Lane w1233: that is what the CODE
                              says. What one CALL declares is read from its own words, `op_function_lifetime`: a
                              call that marks no tensor "@inplace" and takes no "@state" is OPL_LENDS, lane w1251.)

WHAT THE PLANNER IS TOLD OF A CALL BESIDE ITS WORDS (lane w1251; THE STAMP, `OPN_*`). The words of a call say what it
does to its operands' storage. Whether two equal calls answer the same words is not in them: it is the function's own
(it reads or writes the process's state; it draws). The session that holds the program asks the front for it ONCE a
program, when the program's plan is made (autograd/program_calls.mojo `call_stamps`: the function's description and
its signature, no call of the function), and hands the planner one word a node:
  OPN_READ        the word was made (0: nothing is known of the call beyond its words)
  OPN_REPEATABLE  two calls of these words on the same operands answer the same words and do nothing else: THE
                  FUNCTION'S SCHEMA ROW SAYS SO ("repeatable": true; audit w1251a: a positive fact, never the absence
                  of a seed's name), and behind that declaration the fences: the function
                  reads and writes no process state, writes no array in place, takes no seed and no generator, and the
                  call names no object, no state and no tensor to write. Two such nodes are ONE (duplicate elimination,
                  as OPD_REPEATABLE of an operation's code). A function whose row says nothing is never merged.
  OPN_ELEMENTWISE the call is repeatable and the function's row says "elementwise": true: each element of its answer
                  depends on the same element of its array arguments alone (audit w1251a; `program_elementwise`).
  OPN_WORLD       the function reads or writes the process's state (the front's flag): what an operation BEHIND it
                  computes may differ from the equal one before it, so duplicate elimination starts anew behind it, as
                  behind an operation that writes in place.
A call that is neither is never merged and bars nothing: a draw is never made one with another, and no pass moves a call.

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
element. A leaf: no import of a module of ours (the standard library's `is_defined` alone, for one experiment's
switch). State: none."""
from std.sys.compile import is_defined

#: the properties (module note)
comptime OPD_REPEATABLE = 1
comptime OPD_SHAPE_WORDS = 2
comptime OPD_AXIS_WORDS = 4
comptime OPD_EXPANDS = 8
comptime OPD_WORD_MAP = 16
comptime OPD_CHAIN_PAIR = 32
comptime OPD_HALF_OK = 64  # (its text stands with the codes that declare it: `op_declares`)

#: a chain of elementwise steps as one operation (module note, THE CHAIN'S WORDS; lane w1176). The code is the planner's
#: own: no program is captured, saved or loaded with it (autograd/program.mojo PROGRAM_MAX_CODE stays below it)
comptime OPC_CHAIN = 315
#: the steps one chain holds, and how many of them may carry floating-point argument words: what one launch's argument
#: slots carry (autograd/import_ops.mojo THE CHAIN: six step words, four pairs of floats)
comptime CHAIN_MAX_STEPS = 6
comptime CHAIN_MAX_FLOAT_STEPS = 4
#: word [0] of a chain (THE CHAIN'S WORDS): the bits that hold the step count, and the mark of a training step's chain
comptime CHAIN_STEPS_MASK = 15
comptime CHAIN_THROUGH = 16
#: a step's operand selectors (THE CHAIN'S WORDS)
comptime CHAIN_REG = -1
comptime CHAIN_NONE = -2
#: `op_chain_step`
comptime CHAIN_STEP_NONE = 0
comptime CHAIN_STEP_MAP = 1
comptime CHAIN_STEP_PAIR = 2
#: the codes whose recorded words `op_chain_step` reads (autograd/ops_api.mojo OPS_ADD, OPS_DIV, OPS_SCALE, OPS_GELU,
#: OPS_LEAKY_RELU, OPS_ELU, OPS_HARD_SIGMOID, OPS_CLIP, OPS_POW, OPS_LOGICAL: the same numbers)
comptime OPC_ADD = 2
comptime OPC_DIV = 5
#: the reductions that may end a chain (`op_chain_fold`; autograd/ops_api.mojo OPS_SUM, OPS_MEAN, OPS_SUM_N, OPS_MEAN_N)
comptime OPC_SUM = 15
comptime OPC_MEAN = 16
comptime OPC_SUM_N = 35
comptime OPC_MEAN_N = 36
comptime OPC_SCALE = 12
comptime OPC_GELU = 49
comptime OPC_LEAKY_RELU = 52
comptime OPC_ELU = 53
comptime OPC_HARD_SIGMOID = 54
comptime OPC_HARD_SWISH = 55
comptime OPC_CLIP = 56
comptime OPC_POW = 65
comptime OPC_MINIMUM = 66
comptime OPC_MAXIMUM = 67
comptime OPC_COMPARE = 69
comptime OPC_LOGICAL = 70
#: lane w1199: the import family's pairs are steps of a chain too (`op_chain_step`; the module note, A STEP OF A CHAIN).
#: It acts where chains are formed (autograd/program_optimize.mojo GRAPH_CHAIN_FUSION). ELIGIBLE in an `identical`
#: build: the chain calls the pair's own scalar function on the words its launch loads (autograd/import_ops.mojo THE
#: CHAIN, bit 15 of a step word).
#: DEFAULT ON BY JUDGMENT (Fable, lane w1251, 2026-12-31; no A/B owed): -D MOJOLEARN_GRAPH_CHAIN_PAIRS_OFF=1 ends it.
#: THE REASONING: lane w1223 read the pairs' words and their backward through (~/mojolearn-evidence/w1199/proofs.md
#: section 7) and left them off, LAST, for one doubt: they make the chain's kernel larger, on Apple's shader compiler.
#: That doubt is the kernels' own switch now (autograd/chain_rule.mojo CHAIN_KERNEL: an Apple GPU build holds none by
#: default and runs every chain's steps), and `chain_value` holds the pairs' two calls of `imp_binary_value` in every
#: build that holds the kernel whether or not a chain uses them: this word decides only which nodes the PLANNER
#: makes steps. A pair as a step saves the launch and the stored words every other step saves. For the Apple run the
#: kernel is counted as it is, pairs included; if it is over the budget the pairs' calls are what is cut first (its
#: needs line).
comptime CHAIN_IMPORT_PAIRS = not is_defined["MOJOLEARN_GRAPH_CHAIN_PAIRS_OFF"]()

#: the operations whose recorded integer words a pass decodes (autograd/ops_api.mojo OPS_RELU, OPS_TRANSPOSE,
#: OPS_RESHAPE, OPS_RESHAPE_N, OPS_PERMUTE, OPS_EXPAND: the same numbers; that file's are the session's dispatch, these
#: the planner's, so that the planner compiles no session). The layout of each one's words is stated where it is read
comptime OPC_MATMUL = 1
comptime OPC_MATMUL_N = 38
comptime OPC_LINEAR = 19
comptime OPC_SIGMOID = 7
comptime OPC_TANH = 8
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
#: a checkpointed segment (autograd/nn_ckpt.mojo OPS_CHECKPOINT: the same number), the place of its recompute word among
#: its integers (that file's WORDS: [format, fingerprint low, high, n_out, n_params, recompute, ...]), and the value the
#: PLANNER writes there (lane w1200b, autograd/program_checkpoint.mojo: 0 the plain form, 1 a user's checkpoint, 2 one
#: the planner made of a step's own nodes: the segment's shapes are the run's, and its lifetime is known)
comptime OPC_CHECKPOINT = 119
comptime CKPT_WORD_RECOMPUTE = 5
comptime CKPT_PLANNED = 2

#: `op_lifetime` (module note)
comptime OPL_UNDECLARED = 0
comptime OPL_OWN = 1
comptime OPL_SHARES = 2
comptime OPL_KEEPS = 3
comptime OPL_LENDS = 4

#: THE STAMP of a call (module note, WHAT THE PLANNER IS TOLD OF A CALL BESIDE ITS WORDS)
comptime OPN_READ = 1
comptime OPN_REPEATABLE = 2
comptime OPN_WORLD = 4
#: audit w1251a: the function DECLARES that it is elementwise in its arrays (its schema row's "elementwise": true):
#: autograd/program_calls.mojo `program_elementwise` reads it for the solvers' replay door
comptime OPN_ELEMENTWISE = 8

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


#: log(1 + x), exp(x) - 1, arctan, arcsin and tan of a program the library wrote (audit w1474a; core/elementary_words.mojo EW_CODE and
#: EW_COUNT: the same numbers; autograd/special_session.mojo `spf_session_op` holds them equal): one tensor, its shape, no words
comptime OPC_ELEMENTARY = 320
comptime OPC_ELEMENTARY_LAST = 324


@always_inline
def op_is_elementary(code: Int) -> Bool:
    """Whether `code` is one of the five functions of OPC_ELEMENTARY: its word t is a function of the operand's word t."""
    return code >= OPC_ELEMENTARY and code <= OPC_ELEMENTARY_LAST


@always_inline
def op_declares(code: Int) -> Int:
    """The properties operation `code` declares (OPD_* bits; module note). 0 for a code that declares none."""
    var word = 0
    # OPD_HALF_OK (lane w1195): the operation may stand in a half-precision part of a program, in one of two ways. A
    # PRODUCT (matmul, linear) may read its first two operands rounded to 16 bits, its sum kept in float32: the
    # operations autocast runs in half precision here (autograd/amp.mojo WHAT RUNS IN HALF PRECISION). A MAP (it declares
    # OPD_WORD_MAP too) may read such a product's answer: |f(x + e) - f(x)| <= L |e| with L at most 1.13 (relu, tanh and
    # clip 1, sigmoid 1/4, gelu 1.13), so it does not enlarge the product's error. Read by a `fast` pass alone
    # (autograd/program_optimize_fast.mojo `fast_half_products`)
    if (code == OPC_MATMUL or code == OPC_MATMUL_N or code == OPC_LINEAR or code == OPC_RELU or code == OPC_SIGMOID
            or code == OPC_TANH or code == OPC_GELU or code == OPC_CLIP):
        word |= OPD_HALF_OK
    if code >= OPC_ADD and code <= OPC_DIV:
        word |= OPD_CHAIN_PAIR  # (lane w1176: add, subtract, multiply, divide; the body read is in the module note)
    if op_is_elementary(code):  # (not OPD_WORD_MAP: the chain's kernel holds no body of theirs, autograd/import_ops.mojo THE CHAIN)
        word |= OPD_REPEATABLE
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


def op_chain_step(code: Int, operands: Int, integers: Int, first: Int, floats: Int, f0: Float32, f1: Float32) -> Int:
    """Whether operation `code`, recorded with `operands` operands, `integers` integer words (`first` the first of them, 0
    when it has none) and `floats` floating-point words (`f0`, `f1` the first two, 0 where it has fewer), is a step of a
    chain (CHAIN_STEP_*; module note, A STEP OF A CHAIN). CHAIN_STEP_NONE for an operation that declares neither
    property, and for one whose recorded words the session would refuse."""
    var said = op_declares(code)
    if (said & OPD_CHAIN_PAIR) != 0:
        return CHAIN_STEP_PAIR if operands == 2 else CHAIN_STEP_NONE
    comptime if CHAIN_IMPORT_PAIRS:
        # lane w1199: the import family's pairs, with the words the session admits them with (autograd/ops_api.mojo
        # `_import_op`): pow of two tensors, minimum, maximum; a comparison with its kind word 0 .. 5; logical and / or
        # (kind word 1 or 2)
        if operands == 2:
            if code == OPC_POW or code == OPC_MINIMUM or code == OPC_MAXIMUM:
                return CHAIN_STEP_PAIR
            if code == OPC_COMPARE:
                return CHAIN_STEP_PAIR if integers >= 1 and first >= 0 and first <= 5 else CHAIN_STEP_NONE
            if code == OPC_LOGICAL:
                return CHAIN_STEP_PAIR if integers >= 1 and (first == 1 or first == 2) else CHAIN_STEP_NONE
    if (said & OPD_WORD_MAP) == 0 or operands != 1:
        return CHAIN_STEP_NONE
    # the words each map is admitted with (the session's `_need` counts are "at least")
    if code == OPC_SCALE or code == OPC_LEAKY_RELU or code == OPC_ELU or code == OPC_POW:
        return CHAIN_STEP_MAP if floats >= 1 else CHAIN_STEP_NONE
    if code == OPC_HARD_SIGMOID:
        return CHAIN_STEP_MAP if floats >= 2 else CHAIN_STEP_NONE
    if code == OPC_CLIP:
        # (the session refuses low > high; a bound that is not a number passes that test there too)
        return CHAIN_STEP_MAP if floats >= 2 and not (f0 > f1) else CHAIN_STEP_NONE
    if code == OPC_GELU:
        return CHAIN_STEP_MAP if integers >= 1 and (first == 0 or first == 1) else CHAIN_STEP_NONE
    if code == OPC_LOGICAL:
        return CHAIN_STEP_MAP if integers >= 1 and first == 0 else CHAIN_STEP_NONE
    return CHAIN_STEP_MAP


def op_chain_fold(code: Int, operands: Int, integers: Int, first: Int) -> Bool:
    """Whether operation `code`, recorded with `operands` operands and `integers` integer words (`first` the first of
    them), is a reduction that may END a chain as its last step (lane w1199; THE CHAIN'S WORDS: the step count then
    includes it, at most CHAIN_MAX_STEPS steps before it): a sum or a mean whose value is the tape's blocked fold of
    its operand's matrix view (autograd/tape.mojo `_reduce`), in the forms whose session result IS that fold's tensor:
    sum, mean (15, 16) with their axis word -1 (every word), 0 or 1; the rank-N sum and mean (35, 36) with the one
    word -1 (default keepdims, no axis: every word, a (1, 1) answer). The fold then takes the chain's words as its
    terms (autograd/chain_ops.mojo A CHAIN INTO A REDUCTION); every other form stays its own operation."""
    if operands != 1:
        return False
    if code == OPC_SUM or code == OPC_MEAN:
        return integers >= 1 and first >= -1 and first <= 1
    if code == OPC_SUM_N or code == OPC_MEAN_N:
        return integers == 1 and first == -1
    return False


def op_chain_floats(code: Int) -> Bool:
    """Whether a step of operation `code` carries floating-point parameters in the chain's one launch (one of its
    CHAIN_MAX_FLOAT_STEPS pairs): scale's factor, leaky_relu's and elu's alpha, hard_sigmoid's and hard_swish's two
    (hard_swish records none: its launch carries 1/6 and 1/2), clip's bounds, pow's exponent."""
    return (code == OPC_SCALE or code == OPC_LEAKY_RELU or code == OPC_ELU or code == OPC_HARD_SIGMOID
            or code == OPC_HARD_SWISH or code == OPC_CLIP or code == OPC_POW)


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
    if code == OPC_CHAIN:
        # lane w1176: its steps are OPL_OWN operations (maps and the four elementwise pairs), and so is the chain: the one
        # launch, or the steps run one by one, read the operands and write storage the chain's own node took
        return OPL_OWN
    if op_is_elementary(code):  # (autograd/special_api.mojo `spf_unary`: storage it reserved)
        return OPL_OWN
    return OPL_UNDECLARED


#: a public function's (or a class's, or a method's) call as a node, and one more output of that call
#: (autograd/function_node_words.mojo OPS_FUNCTION, OPS_FUNCTION_OUTPUT: the same numbers)
comptime OPC_FUNCTION = 310
comptime OPC_FUNCTION_OUTPUT = 311


def op_function_lifetime(words: List[Int], first: Int, stop: Int) -> Int:
    """WHAT A FUNCTION NODE DECLARES OF ITS OPERANDS' STORAGE (lane w1233; OPL_*): the ONE statement of it, read by the
    planner once a node when a description is planned (autograd/program_optimize.mojo `_life`) and by the catalog's
    reader for every public function (tools/ops/capability_facts.py `node_declares`), from THE NODE'S OWN WORDS,
    words[first : stop] (autograd/function_node_words.mojo `fn_words_of`: [format 1, key low, key high, the path's byte
    count, its bytes, the arguments' byte count, the bytes of their JSON object]). Nothing is asked per call or per step.

    WHY THE CALL'S OWN WORDS ARE THE SOURCE. Every public function has the one code, so the code says nothing; what a
    call may do to a tensor is said by the MARKS of its arguments, which are bytes of the node:
      "@inplace"   the tensor is written in place (autograd/function_node.mojo `fn_plan_marks`: FN_SP_WRITES is set for a
                   marked argument and for no other; a function whose schema writes an array takes a tensor there only
                   under the mark)
      "@state"     an estimator's state is taken: the method may write it (a fit) and what it keeps of its arrays lives
                   with the state
    A call that holds either mark is OPL_UNDECLARED, as every function node was. Every other call (a function over
    arrays and values, a class's constructor) is OPL_LENDS (lane w1251; lane w1233 answered OPL_KEEPS, which held the
    value to the run's end too): it writes no operand; its operands keep their storage to the run's end, which covers
    the other two things the module note says of code 310 (it may answer an operand itself, and lend an operand to a
    store for the run); its value is storage of its own or words of its RESULT, no slot of the tape's (the module
    note, OPL_LENDS). A string VALUE that spells a mark is read as the mark: the safe side.
    NOT IN THE WORDS, and where it is: whether two equal calls are one (OPD_REPEATABLE of a code). Whether a function
    draws or reads process state is its schema's ("process_state", a seed parameter), which no word of the node
    carries: the session asks the front once a program and hands the planner THE STAMP (module note, OPN_*); without a
    stamp a function node is never merged with another, so a draw never is. What its backward reads: its operands are
    held by this declaration whatever it reads, and its value is read by the rule that keeps its answer
    (autograd/function_rule_kit.mojo `keep_answer`), known when the node is bound and not before: the step record holds
    the value of a call a gradient flows through (autograd/program_optimize.mojo `step_record`)."""
    if stop - first < 5 or words[first] != 1:
        return OPL_UNDECLARED
    var count = words[first + 3]
    var at = first + 4 + count  # (where the arguments' byte count stands)
    if count < 1 or at >= stop:
        return OPL_UNDECLARED
    var end = at + 1 + words[at]
    if words[at] < 0 or end > stop:
        return OPL_UNDECLARED
    var i = at + 1
    while i + 4 < end:  # small-loop(the bytes of one node's arguments, once a node of a plan)
        if words[i] == 34 and words[i + 1] == 64:  # '"@'
            # lane w1267, A DEFECT CLOSED: the test read three letters, "@inp", which "@input" begins with too, so EVERY
            # call that names a tensor answered OPL_UNDECLARED and nothing lane w1251 gave a call (OPL_LENDS) was ever
            # taken for one. The fourth letter tells them apart: "@inpl(ace)" against "@inpu(t)"
            if (words[i + 2] == 105 and words[i + 3] == 110 and words[i + 4] == 112 and i + 5 < end
                    and words[i + 5] == 108):  # "@inpl(ace)
                return OPL_UNDECLARED
            if (i + 7 < end and words[i + 2] == 115 and words[i + 3] == 116 and words[i + 4] == 97
                    and words[i + 5] == 116 and words[i + 6] == 101 and words[i + 7] == 34):  # "@state"
                return OPL_UNDECLARED
        i += 1
    return OPL_LENDS


#: `op_backward_reads` (lane w1200): bit j, j < 30: the backward reads operand j's value; OPB_OUTPUT: it reads the
#: operation's own value; OPB_ALL: every operand and the value (the answer of an operation no row names)
comptime OPB_OUTPUT = 1 << 30
comptime OPB_ALL = (1 << 31) - 1


def op_backward_reads(code: Int) -> Int:
    """WHAT THE BACKWARD OF OPERATION `code` READS OF THE FORWARD'S VALUES (OPB_*; lane w1200; the memory plan of a
    training step, autograd/program_optimize.mojo `program_step_placement`, reads it): which of its operands' values, and
    whether its own value, any derivative it records reads again after the forward, into whichever operand, by whatever
    route the session takes for the run's shapes. A value no reader's row names, and whose own operation's row does not
    name OPB_OUTPUT, is read by no backward, and its storage is free after its last forward reader.

    THE ANSWER FOR AN OPERATION WITHOUT A ROW IS EVERYTHING (OPB_ALL): its operands and its value live to the step's
    end, as they did. A ROW IS WRITTEN WITH THE READING OF EVERY NODE THE OPERATION RECORDS (autograd/ops_api.mojo
    `_op_run_tensors`, then autograd/tape.mojo `_vjp_needs` and `_backward` for the tape's own kinds and the rule set's
    `reads` for a rank-N route):
      1  matmul              the other operand, never the product (tape MATMUL; its strided form reads the operands'
                             buffers; rank-N: autograd/rankn_bmm.mojo `reads`; a one-dimensional operand is a view of it)
      2, 3  add, subtract    nothing: the upstream alone, folded where an operand broadcasts (rank-N:
                             autograd/rankn_fold.mojo `reads`)
      4  multiply            the other operand, never the product
      5  divide              no row: the divisor's edge reads both operands and the quotient
      6 relu, 7 sigmoid, 8 tanh, 9 exp, 11 sqrt   their own value, never the operand
      10 log                 its operand
      12 scale               nothing (the factor is a recorded word)
      13 transpose           nothing (the upstream moves back through the strides)
      15, 16 sum, mean       nothing (the upstream is repeated; the factor is a recorded word)
    A leaf: no import. Asked once a node when a step's plan is made, never in a step."""
    if code == 2 or code == 3 or code == 12 or code == 13 or code == 15 or code == 16:
        return 0
    if code == 1 or code == 4:
        return 3
    if code == 10:
        return 1
    if code == 6 or code == 7 or code == 8 or code == 9 or code == 11:
        return OPB_OUTPUT
    return OPB_ALL


def op_kept_word(code: Int, integers: Int, first: Int) -> Bool:
    """Whether operation `code`, recorded with `integers` integer words (`first` the first of them, 0 when it has none),
    is an activation whose forward may store one more word a value for its backward (lane w1200b; the step record's
    `word_kept`, autograd/program_step_record.mojo; the word and its kernels: autograd/kept_ops.mojo): silu (51), gelu
    in its tanh form (49 with approximate = 1) and mish (164). Written with the reading of each one's dispatch: 51 and 49
    autograd/ops_api.mojo `_import_op` (imp_unary IMP_SILU; IMP_GELU_TANH where ints[0] == 1), 164
    autograd/session_ops_rest.mojo (imp_unary IMP_MISH). A leaf: no import. Asked once a node when a record is made."""
    return code == 51 or (code == OPC_GELU and integers >= 1 and first == 1) or code == 164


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
    if code <= OPD_TENSOR_LAST or code == OPC_CHAIN:
        # (lane w1176: a chain's steps are the session's own elementwise operations: a fusion inside the tensor family)
        # the layers, the draws and the losses that took codes among the first tensor operations
        if (code == 19 or code == 20 or code == 21 or code == 23 or (code >= 24 and code <= 28) or code == 32
                or (code >= 44 and code <= 46)):
            return OPF_NEURAL
        if code == 47:
            return OPF_UNKNOWN
        return OPF_TENSOR
    if code == 118 or code == 119 or code == 120 or code == 126 or code == 127:
        return OPF_CONTROL  # (lane w1418: 127, the pull of a program it holds: autograd/program_pull.mojo)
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
    if op_is_elementary(code):
        return OPF_TENSOR  # elementwise maps, as exp and log are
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
