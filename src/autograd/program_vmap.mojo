# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AUTOMATIC VECTORIZATION OF A CAPTURED PROGRAM (lane w1301, 2026-12-31; the design: ~/mojolearn-evidence/w1301/design.md
section 2; the reference for the names and their meaning: JAX's public `jax.vmap(fun, in_axes=0, out_axes=0,
axis_size=None)`; no code of any implementation was read).

`program_vmap(p, in_axes, out_axes, size)` answers the program that computes p on `size` UNITS at once: every mapped
input carries one more axis, the units', and so does every output; unit b of each output is p's output on unit b of
the mapped inputs and on the unmapped inputs and the parameters as they are. IT IS A REWRITE OF THE PROGRAM'S WORDS:
host words, once a call; no kernel, no operation code and no session state is new. The mapped program is a program:
it is saved, loaded, inspected, validated, optimized, run, differentiated when it runs, and mapped again.

WHAT THE TRANSFORM KEEPS OF EVERY VALUE OF p: whether it depends on a mapped input (`bat`: its mapped value has the
units' axis FIRST), and its PER-UNIT shape where the program's words say it (`shape_of_node`: the inputs' and the
parameters' recorded shapes, the outputs' recorded shapes, and the rule of each operation the transform reads).

THE HOIST. A node none of whose operands depends on a mapped input is copied as it is: it runs ONCE, whatever the
count of units, and its value is repeated only where an operation needs it as units (a concatenation, a call that takes
units, an output). GRAPH_VMAP_HOIST below.

THE RULES, by what an operation DECLARES (autograd/op_declared.mojo) and its recorded words (their layout is read from
autograd/ops_api.mojo `_op_run_tensors`, `_import_op`, `_reshape_n`, `_reduce_n`, `_swap`, `_piece`, `_concat`, stated
beside each rule below). The rule a node took is the report's (`VmapResult.rule`), so a caller sees what was batched.
  RULE_A  elementwise: the units are one more leading axis and the node is the recorded node. A map of one operand
          (OPD_WORD_MAP, detach, copy); a pair of two (OPD_CHAIN_PAIR; pow, minimum, maximum, a comparison, logical and /
          or) and `where`, whose operands broadcast from the right: a mapped operand of lower per-unit rank than another
          operand is given its missing axes BEHIND the units' axis (a reshape: a view). THE SAME BITS A UNIT: word t of
          the value is a function of word t of each operand (the declarations' own meaning).
  RULE_B  the operation has an axis, or leading axes, of its own: the recorded words are rewritten for one more
          leading axis and the kernel is the operation's own. Each rule states what it writes. A convolution, a pool
          and the class loss have a batch axis already: the units are folded into it (two views around the one node).
  RULE_C  a call of a public function whose schema row declares "elementwise" (the stamp OPN_ELEMENTWISE,
          autograd/program_calls.mojo): the recorded node. Behind GRAPH_FUNCTION_POINTS, the same word and the same
          premise as the solvers' replay over many points (that file's note: the rows' declarations are not run yet).
  RULE_D  a call of a function whose row declares "batched" (FUNCTION_BATCHED below), where the call has the form the
          function's body of many problems takes (`_batched_call`: the mapped tensors are arrays that may carry the
          problems' axis, and every answer the program reads carries it): THE RECORDED NODE, ONCE FOR ALL UNITS. A
          mapped integrate.solve_ivp (y0 mapped, t_eval given), optimize.minimize and optimize.root (x0 mapped) are one
          call each: the family's own launch across the problems, a device thread or a host task a problem.
  RULE_E  every other operation whose units do not depend on each other (a tensor operation that declares
          OPD_REPEATABLE and writes no operand; a call that writes no tensor, takes no state, and whose function
          neither draws nor touches the process's state, `_call_units`): the node is written once A UNIT, on that
          unit's slice of its mapped operands
          (a narrow and a squeeze: views), and the units' answers are joined along a new first axis. One run of the
          program, `size` independent launches (or calls) inside it; each unit's words are the recorded node's on
          that unit, exactly. The program grows by a few nodes a unit: refused above VMAP_MAX_NODES.
  REFUSED IN WORDS, naming the operation or the function: one that draws, writes an operand or carries state, runs a
          program of its own (a scan, a checkpointed segment, a custom operation), or declares nothing repeatable.
  A RULE_D CALL'S GRADIENT (lane w1301c): a backward through the mapped program's one call of optimize.root or
          optimize.minimize is served: the solvers' rule of one start, once a start, on that start's rows
          (optimize/rules_solvers.mojo A BATCH OF PROBLEMS). integrate.solve_ivp's is served by the continuous adjoint
          (adjoint='continuous' in the call): the batched form keeps no steps (it excludes dense_output), so the
          explicit methods' default, the derivative of the solver's own steps, has nothing to replay and refuses in
          its words; the same call written once a unit (dense_output=True) has that derivative.

BITS (`identical`). RULE_A, RULE_E: the same bits a unit as the unmapped program, by the reasons above. RULE_B: the
operation's own kernel on one more axis. Where it moves words (transpose, permute, reshape, narrow, concat, pad,
expand) and where it works along an axis the rule shifts (softmax along an axis, cumsum, argmax), a unit's words are
made from that unit's words by the same operations in the same order. DECIDED BY READING THE KERNELS (lane w1301b):
  A SUM AND A MEAN: THE SAME BITS A UNIT, in every form. Every sum of the tape and of the rank-N family is the one
    blocked fold (autograd/fold.mojo `blocked_fold`: leaves of 64 consecutive terms added ascending from +0.0, then
    the leaves' partials ascending, a tree of 64): its order is a function of the COUNT of an output's terms and of
    their order alone. A unit's terms are the same words in the same row-major order on both routes: "every element"
    of a unit is one row of the mapped tensor's (units, count) view (autograd/rankn_fold.mojo `rankn_sum`: a trailing
    block of axes is the tape's sum along the columns), and a sum over an inner axis is the rank-N leaf
    (autograd/rankn_fold_ops.mojo `op_rn_reduce_part`: the same chain, the same finish, the same tree). A mean's
    factor is 1 / the same count. A max, an any and an all have no order.
  A PRODUCT OF MATRICES (matmul, linear): THE SAME BITS A UNIT WHERE ITS INNER DIMENSION K IS AT MOST 64, and for a
    longer K wherever the unit's product and the mapped product are on the same side of the GEMM's split rule
    (sequence/gemm_split.mojo `gemm_split_shape(M, N, K)`: shape only). Below 65 terms every route folds an element's
    terms in one chain, k ascending. Above, a product of few cells folds them in blocks of `gemm_split_block(K)`
    terms and one of many cells in the one chain, and the mapped product has `size` times the unit's rows (an
    unmapped second operand: one GEMM of size * M rows) or is the batched kernel's one chain (both operands mapped:
    autograd/rankn_bmm.mojo): where that differs from the unit's own choice, BITS CHANGE against the unmapped program:
    the unit's elements are folded in the mapped product's order. Both orders are the same on the host and on every
    vendor (the rule reads the shape alone), so the mapped program's bits are one version's on every column; the
    mapped route (one launch) stays.
  A CONVOLUTION, THE UNITS FOLDED INTO ITS BATCH (lane w1301c; read: autograd/rankn_conv.mojo `_rankn_conv`): its
    im2col and its output launch move words and add the bias an element (a unit's words from that unit's words); its
    product is ONE GEMM of (N OH OW) rows by K = C KH KW terms (`rn_conv_gemm`: the launch decides the split by
    `gemm_split_shape(rows, out_channels, K)`), so it is THE PRODUCT'S RULE above with the unit's rows N OH OW against
    the mapped rows units * N OH OW: the same bits a unit for K <= 64 and wherever the split rule answers alike for
    both row counts, else BITS CHANGE against the unmapped program, the same on the host and every vendor. A grouped
    convolution's product is the batched kernel's one chain a word (OP_RN_BMM): THE SAME BITS. Session.conv2d never
    takes the direct route (autograd/rankn_conv_direct.mojo is the 3-D convolutions').
  A POOL: THE SAME BITS (a window's maximum, or its sum in tap order over a constant divisor: a word of its own window).
  THE CLASS LOSS, THE UNITS FOLDED INTO ITS ROWS (lane w1301c): with reduction 'none' THE SAME BITS (a row's loss is made
    from that row). With 'mean' and 'sum' of FLOAT codes (the fused node, autograd/tape.mojo `cross_entropy_classes`:
    "the same row term, the same fold, the same factor identical_div(1, rows)"): THE SAME BITS, by the sum's rule above.
    With ids (int32 words: autograd/ce_classes_body.mojo `slo_class_loss`) the unmapped 'sum' is one fold of rows *
    classes terms and its 'mean' that sum divided by the kept count, where the folded form sums each row's classes,
    then the unit's rows, times 1 / rows: BITS CHANGE against the unmapped program (another association of the same
    terms; the same on the host and every vendor). The folded form (one launch) stays, on every column together.
  A CONVOLUTION WITH A MAPPED KERNEL (lane w1341): one grouped convolution, whose product is the batched kernel's one
    chain a word: THE SAME BITS where the unit's own convolution is grouped or its product does not split, else BITS
    CHANGE, the same on the host and every vendor. LAYER_NORM AND RMS_NORM WITH MAPPED WEIGHTS: the kernel's operations in
    its order on stored intermediates: a word differs only where a normalized word is subnormal (its store flushes it).
    THE OTHER POOLS (one, two and three axes with their options, the adaptive ones): THE SAME BITS, as a pool above. THE
    CLASS LOSS WITH ignore_index OR CLASS WEIGHTS: 'none' THE SAME BITS; 'sum' may change where the unmapped loss takes
    the general class loss; a 'mean' with ignore_index is a quotient here and a product with 1 / count there.
  SAID FOR EACH PROGRAM (audit w1333): `VmapResult.exact`, by operation, and Program.vmap_report's "same_bits": whether
    a unit of the mapped value is bit for bit the operation's answer on that unit alone, decided from the shapes and
    the count of units by the product's own rule (`_split_alike`). A caller who needs a unit's own bits above 64 terms
    reads it there before anything runs.
  WHY A MAPPED PRODUCT DOES NOT TAKE THE UNIT'S SPLIT (audit w1333; asked: can the rule be keyed on the per-unit shape,
    a parameter, so that a mapped program answers a unit's bits always). Not written, and exactly why:
    1. WHERE THE ORDER IS DECIDED. The fold's order of a product is chosen at its LAUNCH, in the executors
       (sequence/gemm_split.mojo `gemm_split_on`, which HostExec and DeviceExec share), from the launch's own rows,
       columns and terms. The one thing a launch can ask is the chain at every row count (`gemm_ask_chain`, the
       recurrent family's); nothing asks for the split, though the split's kernel computes a cell by itself and would
       run at any row count. So the KERNELS OF A PRODUCT WITH A SHARED SECOND OPERAND ALLOW IT (matmul, linear, an
       ungrouped convolution: one more ask, "split", read where the chain's ask is read).
    2. WHAT CARRIES THE ASK. The unit's rows must reach that launch from the mapped node: through the node's words,
       the session's replay of it (autograd/ops_api.mojo `_op_run_tensors`), Tape.matmul / Tape.linear /
       `_rankn_conv` and the launch's arguments. Every one of those is the UNMAPPED program's path too: a word a
       product node may carry is a read and a compare at every product of every replay, and an argument through the
       tape's product methods is a store at every product launch. The other carrier is four operation codes of their
       own (a product, a layer, a convolution and a batched product "with the unit's rule"), which cost the unmapped
       path nothing but which the planner's chains and fused layers do not know: the mapped program would then run
       slower than it does. Care (AGENTS.md) says to report such a cost and not to ship it; it is reported here.
    3. BOTH OPERANDS MAPPED. The batched kernel (autograd/rankn_bmm_ops.mojo OP_RN_BMM) folds one chain a word and has
       no split form: a unit whose own product splits (more than 64 terms, few cells) cannot be given its order
       without a second body in that kernel family.
    What decides it is a measurement nobody has asked for: whether a caller needs a unit's own bits above 64 terms
    enough to pay item 2. Until then the contract is the one above, said for each program by the report.

A BOUND BASIS (`basis`): one input of p is no input of the mapped program; its units are the rows of the identity
matrix of its element count, made by nodes (full, cumsum, full, cumsum, a comparison, a reshape). The Jacobians
(autograd/program_transforms.mojo) are the VJP and the JVP mapped over such a basis.

CARE: reached by Program.vmap and the Jacobian methods alone, once a call; a few walks of the program's nodes; RULE_C to
RULE_E ask the front what a function declares, once a call node (`call_stamps`, `_call_units`: find, describe, the
signature, one output's kind; `_batched_call`: one parse of the node's arguments and a question an argument).
Nothing is added to a run. A LEAF over the program's words but for those questions and the product's shape rule
(sequence/gemm_split.mojo `gemm_split_shape`: a function of three numbers, asked once a mapped product). State: none.
Unsafe memory operations: none."""
from std.sys.compile import is_defined
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse, json_kind, json_count,
    json_item, json_member, json_number_int,
)
from core.verify_c import (
    verify_c_function_find, verify_c_function_signature, verify_c_function_output, verify_c_function_reads,
)
from autograd.op_declared import (
    op_declares, op_lifetime, op_function_lifetime, OPD_REPEATABLE, OPD_WORD_MAP, OPD_CHAIN_PAIR, OPL_UNDECLARED,
    OPN_ELEMENTWISE, OPC_MATMUL, OPC_MATMUL_N, OPC_LINEAR, OPC_TRANSPOSE, OPC_RESHAPE, OPC_RESHAPE_N,
    OPC_PERMUTE, OPC_EXPAND, OPC_DETACH, OPC_COPY, OPC_CONCAT, OPC_NARROW, OPC_WHERE, OPC_ARGMAX, OPC_PAD, OPC_SUM,
    OPC_MEAN, OPC_SUM_N, OPC_MEAN_N, OPC_POW, OPC_MINIMUM, OPC_MAXIMUM, OPC_COMPARE, OPC_LOGICAL, OPC_FUNCTION,
    OPC_FUNCTION_OUTPUT,
)
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT
from autograd.program_calls import (
    GRAPH_FUNCTION_POINTS, call_stamps, signature_takes_seed, _flags_of, _text_at,
)
from autograd.program_tools import program_op_name
from autograd.rankn import RN_MAX_RANK, ShapeN, rn_broadcast, rn_normalize_axis, rn_shape
# audit w1333: the product's own rule of its fold's order, a function of the shape alone, read to SAY whether a mapped
# product folds a unit's terms in the unit's own order (`VmapResult.exact`); nothing of a kernel is called
from sequence.gemm_split import gemm_split_shape
from x_cnn.shape_words import _pool_out  # lane w1341: a pooled axis's size, a function of six numbers

#: THE HOIST (the module note). DEFAULT ON BY JUDGMENT (Fable, lane w1301, 2026-12-31; AGENTS.md part 5 "Fable judges the
#: optimizer's switches"; no A/B owed): -D MOJOLEARN_GRAPH_VMAP_HOIST_OFF=1 ends it (every input is repeated to the
#: units first, so every node that reads one is mapped). THE REASONING: it removes work and adds none: a node that
#: reads no mapped value computes the same words for every unit, so it is run once where the other form runs it on
#: `size` copies; every operation that stays is the recorded one on the recorded operands; no random operation is
#: touched (none is mapped at all). WHAT WOULD CHANGE IT: nothing a machine decides; the off switch exists so that a
#: wrong hoist can be told from a wrong rule in one build.
comptime GRAPH_VMAP_HOIST = not is_defined["MOJOLEARN_GRAPH_VMAP_HOIST_OFF"]()

#: A PROGRAM A TRANSFORM MADE HOLDS NO NODE THAT NO OUTPUT READS (`program_prune`). DEFAULT ON BY JUDGMENT (Fable, lane
#: w1301; no A/B owed): -D MOJOLEARN_GRAPH_VMAP_PRUNE_OFF=1 ends it. THE REASONING: it only removes nodes, each a
#: repeatable tensor operation that writes no operand (`_prunable`): nothing that draws, writes, calls a function or
#: carries state is ever removed, and no node that stays changes its words. The derivative transforms rely on the
#: removal for COST alone (the transposed VJP leaves the values computed from a zero cotangent unread), never for
#: their answer.
comptime GRAPH_VMAP_PRUNE = not is_defined["MOJOLEARN_GRAPH_VMAP_PRUNE_OFF"]()

#: an input that is not mapped (`in_axes`: JAX's None)
comptime VMAP_UNMAPPED = -1000000
#: the most nodes a mapped program may hold (RULE_E writes a node a unit)
comptime VMAP_MAX_NODES = 65536

#: the rule a node of the source took (`VmapResult.rule`)
comptime RULE_UNMAPPED = 0
comptime RULE_A = 1
comptime RULE_B = 2
comptime RULE_C = 3
comptime RULE_D = 4
comptime RULE_E = 5

#: mojolearn_function_describe's *flags bit of a function whose schema row declares "batched" (lane w1301:
#: capi/mojolearn_core.h MOJOLEARN_FUNCTION_BATCHED, core/function_call.mojo FUNCTION_BATCHED, restated: the planner
#: compiles nothing of a call; the generator, the layout and describe carry it: tools/ops/gen_function_schema.py
#: `check_batched`). The bit below MOJOLEARN_FUNCTION_ELEMENTWISE (2^26). What the row says of each array and answer is
#: asked by name (`_batched_call`).
comptime FUNCTION_BATCHED = 33554432
#: the same word's bit of a function that reads or writes the process's state (core/function_call.mojo
#: FUNCTION_PROCESS_STATE, restated as autograd/program_calls.mojo restates it)
comptime _FUNCTION_PROCESS_STATE = 536870912
#: mojolearn_function_output's kind of an output that is an object's state (autograd/function_node.mojo
#: FN_KIND_STATE: the same number)
comptime _OUTPUT_KIND_STATE = 3

#: the operation codes whose words a rule reads and op_declared.mojo names no constant for (autograd/ops_api.mojo
#: OPS_SOFTMAX, OPS_LOG_SOFTMAX, OPS_LAYER_NORM, OPS_FULL, OPS_MAX, OPS_SOFTMAX_N, OPS_LOG_SOFTMAX_N, OPS_ANY_ALL,
#: OPS_CUMSUM, OPS_RMS_NORM: the same numbers)
comptime _ADD = 2
comptime _MUL = 4
comptime _DIV = 5
comptime _COMPARE_NE = 5  # (OPS_COMPARE's word: not equal)
comptime _RELU = 6  # (then sigmoid 7 and tanh 8: a linear layer's activation words 1, 2, 3 in that order)
comptime _MSE = 24  # (then the absolute, the Huber and the logistic loss: 25, 26, 27)
comptime _BCE_LOGITS = 27
comptime _SOFTMAX = 17
comptime _LOG_SOFTMAX = 18
comptime _LAYER_NORM = 20
comptime _FULL = 30
comptime _MAX = 37
comptime _SOFTMAX_N = 42
comptime _LOG_SOFTMAX_N = 43
comptime _ANY_ALL = 74
comptime _CUMSUM = 75
comptime _RMS_NORM = 77
# lane w1301c: the operations folded into their own batch axis (autograd/ops_api.mojo OPS_CROSS_ENTROPY, OPS_CONV2D,
# OPS_MAXPOOL2D, OPS_AVGPOOL2D; autograd/session_ops_conv.mojo OPS_CONV1D, OPS_CONV2D_ND: the same numbers)
comptime _CROSS_ENTROPY = 28
comptime _CONV2D = 44
comptime _MAXPOOL2D = 45
comptime _AVGPOOL2D = 46
comptime _CONV1D = 130
comptime _CONV2D_ND = 131
# lane w1341: the pools over one, two and three axes with their options, and the adaptive ones (autograd/
# session_ops_pool.mojo OPS_POOL_MAX1D .. OPS_POOL_ADAPTIVE_MAX: the same numbers)
comptime _POOL_FIRST = 140
comptime _POOL_ADAPTIVE_3D = 146
comptime _POOL_LAST = 148


def _is_layer_pool(code: Int) -> Bool:
    return code >= _POOL_FIRST and code <= _POOL_LAST


struct VmapResult(Movable):
    """The mapped program and what the transform did: by node of the SOURCE program its rule (RULE_*) and, for RULE_E,
    the count of units it was written for (0 otherwise); how many values were repeated to the units; whether the
    mapped program's words hold the count of units (it then runs with that count alone); and, by node of the source
    (audit w1333), `exact`: whether a unit of the mapped node's value is, bit for bit, what the recorded node answers
    on that unit alone (the module note's BITS, decided for THIS program's shapes and THIS count of units: False for a
    product of matrices, a linear layer or a convolution whose mapped launch is on the other side of the GEMM's split
    rule than the unit's, and for the class loss of ids reduced a unit; True for everything else)."""
    var program: OpsProgram
    var rule: List[Int]
    var units: List[Int]
    var repeated: Int
    var sized: Bool
    var exact: List[Bool]

    def __init__(out self, var program: OpsProgram, var rule: List[Int], var units: List[Int], repeated: Int, sized: Bool,
                 var exact: List[Bool]):
        self.program = program^
        self.rule = rule^
        self.units = units^
        self.repeated = repeated
        self.sized = sized
        self.exact = exact^


def vmap_rule_word(rule: Int) -> String:
    """A rule's word in the report."""
    if rule == RULE_A:
        return String("a")
    if rule == RULE_B:
        return String("b")
    if rule == RULE_C:
        return String("c")
    if rule == RULE_D:
        return String("d")
    if rule == RULE_E:
        return String("e")
    return String("unmapped")


# ---------------------------------------------------------------- a program's words, rebuilt


def program_like(p: OpsProgram) -> OpsProgram:
    """A program with p's parameters and no input, node or output yet (the transforms write those)."""
    var q = OpsProgram()
    q.live = p.live
    q.params = p.params.copy()
    q.param_shapes = p.param_shapes.copy()
    q.param_kinds = p.param_kinds.copy()
    return q^


def program_put(mut q: OpsProgram, code: Int, args: List[Int], ints: List[Int], floats: List[Float32]) -> Int:
    """One more node of q; its reference."""
    q.code.append(code)
    for i in range(len(args)):  # small-loop(a node's operands)
        q.args.append(args[i])
    for i in range(len(ints)):  # small-loop(a node's integer words)
        q.ints.append(ints[i])
    for i in range(len(floats)):  # small-loop(a node's float words)
        q.fs.append(floats[i])
    q.end_node()
    return q.n_in + len(q.code) - 1


def program_copy_node(p: OpsProgram, k: Int, mut q: OpsProgram, args: List[Int]) -> Int:
    """Node k of p as one more node of q, on the operands `args`: its code, its integer words, its float words and,
    where p keeps the number a float word was rounded from (autograd/program_literals.mojo), that number at the
    word's new index. Its reference in q."""
    q.code.append(p.code[k])
    for i in range(len(args)):  # small-loop(a node's operands)
        q.args.append(args[i])
    for i in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(a node's integer words)
        q.ints.append(p.ints[i])
    for i in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(a node's float words)
        for j in range(len(p.literals.at)):  # small-loop(the program's kept numbers: a handful)
            if p.literals.at[j] == i:
                q.literals.at.append(len(q.fs))
                q.literals.value.append(p.literals.value[j])
        q.fs.append(p.fs[i])
    q.end_node()
    return q.n_in + len(q.code) - 1


def _prunable(p: OpsProgram, k: Int) -> Bool:
    """Whether node k may be left out when nothing reads it: a tensor operation that declares OPD_REPEATABLE (so it
    draws nothing and its value is a function of its operands) and writes no operand, or a detach or a copy."""
    var code = p.code[k]
    if code == OPC_DETACH or code == OPC_COPY:
        return True
    if (op_declares(code) & OPD_REPEATABLE) == 0:
        return False
    var first = p.ints[p.i_at[k]] if p.i_at[k + 1] > p.i_at[k] else 0
    return op_lifetime(code, p.a_at[k + 1] - p.a_at[k], p.f_at[k + 1] - p.f_at[k], first) != OPL_UNDECLARED


def program_prune(p: OpsProgram) -> OpsProgram:
    """p without the nodes no output depends on, where such a node may be left out (`_prunable`); every other node as
    it is, in its order. Two walks of the nodes, once a transform. p itself in a build with the off switch."""
    comptime if GRAPH_VMAP_PRUNE:
        return _pruned(p)
    else:
        return p.copy()


def _pruned(p: OpsProgram) -> OpsProgram:
    """`program_prune`'s body."""
    var n = p.n_nodes()
    var needed = List[Bool](length=n, fill=False)
    for j in range(len(p.outs)):  # small-loop(the program's outputs)
        if p.outs[j] >= p.n_in:
            needed[p.outs[j] - p.n_in] = True
    var last = n - 1
    while last >= 0:  # driver-loop: over the nodes, the last first
        if not needed[last] and not _prunable(p, last):
            needed[last] = True
        if needed[last]:
            for j in range(p.a_at[last], p.a_at[last + 1]):  # small-loop(a node's operands)
                if p.args[j] >= p.n_in:
                    needed[p.args[j] - p.n_in] = True
        last -= 1
    var q = program_like(p)
    q.n_in = p.n_in
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    var moved = List[Int](length=n, fill=-1)
    for node in range(n):  # driver-loop: over the nodes
        if not needed[node]:
            continue
        var args = List[Int]()
        for j in range(p.a_at[node], p.a_at[node + 1]):  # small-loop(a node's operands)
            var rf = p.args[j]
            args.append(moved[rf - p.n_in] if rf >= p.n_in else rf)
        moved[node] = program_copy_node(p, node, q, args)
    for j in range(len(p.outs)):  # small-loop(the program's outputs)
        var rf = p.outs[j]
        q.outs.append(moved[rf - p.n_in] if rf >= p.n_in else rf)
    q.out_shapes = p.out_shapes.copy()
    q.out_ids = p.out_ids.copy()
    return q^


# ---------------------------------------------------------------- the per-unit shape of a node's value


def _is_map(code: Int, operands: Int) -> Bool:
    """A map of one operand: the operation declares OPD_WORD_MAP, or it is a detach or a copy (the operand's words)."""
    if operands != 1:
        return False
    return (op_declares(code) & OPD_WORD_MAP) != 0 or code == OPC_DETACH or code == OPC_COPY


def _is_pair(code: Int, operands: Int) -> Bool:
    """An elementwise operation of two operands that broadcast (autograd/op_declared.mojo OPD_CHAIN_PAIR and the import
    family's pairs, read there: output word t is a scalar function of the two operands' words at t's place)."""
    if operands != 2:
        return False
    return ((op_declares(code) & OPD_CHAIN_PAIR) != 0 or code == OPC_POW or code == OPC_MINIMUM or code == OPC_MAXIMUM
            or code == OPC_COMPARE or code == OPC_LOGICAL)


def _dims_without(s: ShapeN, mask: List[Bool], keep: Bool) -> List[Int]:
    """s's dims with each flagged axis 1 (keep) or left out (autograd/rankn_api.mojo `rn_reduced`'s rule)."""
    var dims = List[Int]()
    for a in range(s.ndim):  # small-loop(a shape's axes)
        if not mask[a]:
            dims.append(s.d[a])
        elif keep:
            dims.append(1)
    return dims^


def _reduce_mask(s: ShapeN, ints: List[Int], first: Int, stop: Int) raises -> List[Bool]:
    """The axes a reduction's words ints[first : stop] list, one flag an axis of s; none listed: every axis
    (autograd/ops_api.mojo `_reduce_n`)."""
    var mask = List[Bool](length=s.ndim, fill=False)
    if stop <= first:
        for a in range(s.ndim):  # small-loop(a shape's axes)
            mask[a] = True
        return mask^
    for i in range(first, stop):  # small-loop(the listed axes: at most 8)
        var a = rn_normalize_axis(ints[i], s.ndim)
        if mask[a]:
            raise Error("an axis is listed twice")
        mask[a] = True
    return mask^


def _matmul_shape(sa: ShapeN, sb: ShapeN) raises -> ShapeN:
    """torch.matmul's answer for operands of at least one dimension (autograd/ops_api.mojo, OPS_MATMUL): a
    one-dimensional first operand is a row, a one-dimensional second one a column, and the added axis is removed."""
    if sa.ndim < 1 or sb.ndim < 1:
        raise Error("matmul takes tensors of at least one dimension")
    var a_dims = List[Int]()
    var b_dims = List[Int]()
    if sa.ndim == 1:
        a_dims.append(1)
    for i in range(sa.ndim):  # small-loop(a shape's axes)
        a_dims.append(sa.d[i])
    for i in range(sb.ndim):  # small-loop(a shape's axes)
        b_dims.append(sb.d[i])
    if sb.ndim == 1:
        b_dims.append(1)
    var na = len(a_dims)
    var nb = len(b_dims)
    if a_dims[na - 1] != b_dims[nb - 2]:
        raise Error("matmul inner dimensions differ")
    var a_lead = List[Int]()
    for i in range(na - 2):  # small-loop(leading axes)
        a_lead.append(a_dims[i])
    var b_lead = List[Int]()
    for i in range(nb - 2):  # small-loop(leading axes)
        b_lead.append(b_dims[i])
    var lead = rn_broadcast(rn_shape(a_lead, "matmul"), rn_shape(b_lead, "matmul"))
    var dims = lead.dims()
    if sa.ndim != 1:
        dims.append(a_dims[na - 2])
    if sb.ndim != 1:
        dims.append(b_dims[nb - 1])
    return rn_shape(dims, "matmul")


def shape_of_node(p: OpsProgram, k: Int, shapes: List[ShapeN], known: List[Bool], values: Int, mut found: Bool) raises -> ShapeN:
    """The shape of node k's value from its operands' shapes (`shapes`, `known`: by place, the program's values then
    its parameters) and its recorded words, for the operations the transform has a rule for; `found` False where the
    words do not say it (an operation that is not read here, an operand of unknown shape). The layout of each
    operation's words is autograd/ops_api.mojo's, named beside each branch. Raises where the words are ones the
    session would refuse; the caller reads that as "not found"."""
    found = False
    var code = p.code[k]
    var first = p.a_at[k]
    var operands = p.a_at[k + 1] - first
    var ni = p.i_at[k + 1] - p.i_at[k]
    var ia = p.i_at[k]
    var ints = List[Int]()
    for i in range(ia, p.i_at[k + 1]):  # small-loop(a node's integer words)
        ints.append(p.ints[i])
    if code == _FULL and operands == 0 and ni >= 1:
        # full: [dims...]; two words are (rows, cols)
        found = True
        return rn_shape(ints, "full")
    if operands < 1:
        return ShapeN.scalar()
    var places = List[Int]()
    for j in range(first, p.a_at[k + 1]):  # small-loop(a node's operands)
        var rf = p.args[j]
        var place = rf if rf >= 0 else values - rf - 1
        if not known[place]:
            return ShapeN.scalar()
        places.append(place)
    var s = shapes[places[0]]
    if _is_map(code, operands) or code == _SOFTMAX or code == _LOG_SOFTMAX or code == _LAYER_NORM or code == _RMS_NORM:
        found = True
        return s
    if code == _SOFTMAX_N or code == _LOG_SOFTMAX_N or code == _CUMSUM:
        found = True
        return s
    if _is_pair(code, operands):
        found = True
        return rn_broadcast(s, shapes[places[1]])
    if code == OPC_WHERE and operands == 3:
        found = True
        return rn_broadcast(rn_broadcast(s, shapes[places[1]]), shapes[places[2]])
    if (code == OPC_MATMUL or code == OPC_MATMUL_N) and operands == 2:
        var product = _matmul_shape(s, shapes[places[1]])
        found = True
        return product
    if code == OPC_TRANSPOSE and operands == 1:
        if s.ndim < 2:
            raise Error("transpose takes a tensor of at least 2 dimensions")
        var dims = s.dims()
        dims[s.ndim - 2] = s.d[s.ndim - 1]
        dims[s.ndim - 1] = s.d[s.ndim - 2]
        found = True
        return rn_shape(dims, "transpose")
    if code == OPC_RESHAPE and operands == 1 and ni == 2:
        found = True
        return ShapeN.matrix(ints[0], ints[1])
    if code == OPC_RESHAPE_N and operands == 1 and ni >= 1:
        # [mode, ...]: 0 dims (one may be -1), 1 flatten start end, 2 squeeze axes (none: every length-1 axis),
        # 3 unsqueeze axis
        var dims = List[Int]()
        if ints[0] == 0:
            var have = 1
            var infer = -1
            for i in range(1, ni):  # small-loop(the new dims: at most 8)
                if ints[i] == -1:
                    if infer >= 0:
                        raise Error("at most one dimension can be -1")
                    infer = i - 1
                    dims.append(1)
                else:
                    have *= ints[i]
                    dims.append(ints[i])
            if infer >= 0:
                if have < 1 or s.count() % have != 0:
                    raise Error("cannot infer the -1 dimension")
                dims[infer] = s.count() // have
        elif ints[0] == 1 and ni == 3:
            var nd = s.ndim if s.ndim > 0 else 1
            var start = rn_normalize_axis(ints[1], nd)
            var end = rn_normalize_axis(ints[2], nd)
            if end < start:
                raise Error("flatten: end must not come before start")
            # the axes before `start`, the product of start .. end as one axis, the axes behind `end` (a tensor without
            # an axis: one axis of length 1)
            var merged = 1
            for a in range(s.ndim):  # small-loop(a shape's axes)
                if a < start:
                    dims.append(s.d[a])
                elif a <= end:
                    merged *= s.d[a]
            dims.append(merged)
            for a in range(end + 1, s.ndim):  # small-loop(a shape's axes)
                dims.append(s.d[a])
        elif ints[0] == 2:
            var listed = List[Int]()
            for i in range(1, ni):  # small-loop(the listed axes)
                listed.append(ints[i])
            var mask = List[Bool](length=s.ndim, fill=False)
            for a in range(s.ndim):  # small-loop(a shape's axes)
                mask[a] = len(listed) == 0 and s.d[a] == 1
            for i in range(len(listed)):  # small-loop(the listed axes)
                var a = rn_normalize_axis(listed[i], s.ndim)
                if s.d[a] != 1:
                    raise Error("squeeze: an axis that is not of length 1")
                mask[a] = True
            dims = _dims_without(s, mask, False)
        elif ints[0] == 3 and ni == 2:
            var at = rn_normalize_axis(ints[1], s.ndim + 1)
            for a in range(s.ndim + 1):  # small-loop(a shape's axes)
                if a == at:
                    dims.append(1)
                if a < s.ndim:
                    dims.append(s.d[a])
        else:
            return ShapeN.scalar()
        found = True
        return rn_shape(dims, "reshape")
    if code == OPC_PERMUTE and operands == 1 and ni >= 1:
        # [mode, ...]: 0 the axes, 1 two axes swapped
        var order = _permutation_of(s.ndim, ints)
        var dims = List[Int]()
        for a in range(s.ndim):  # small-loop(a shape's axes)
            dims.append(s.d[order[a]])
        found = True
        return rn_shape(dims, "permute")
    if (code == OPC_SUM or code == OPC_MEAN) and operands == 1 and ni >= 1:
        # [axis] over the matrix view (rows = every dim but the last): -1 every element (1, 1), 0 the columns' sums
        # (1, cols), 1 the rows' sums (rows, 1); axis 0 of a tensor of one dimension is every element
        # (autograd/ops_api.mojo OPS_SUM)
        if ints[0] < -1 or ints[0] > 1:
            raise Error("a sum's axis word is -1, 0 or 1")
        found = True
        if ints[0] == -1 or (ints[0] == 0 and s.ndim == 1):
            return ShapeN.matrix(1, 1)
        if ints[0] == 0:
            return ShapeN.matrix(1, s.cols())
        if s.ndim >= 3:
            return s.with_last(1)  # (autograd/tape.mojo `_reduce`: the leading dims and (1,) for a tensor of rank 3 or more)
        return ShapeN.matrix(s.rows(), 1)
    if (code == OPC_SUM_N or code == OPC_MEAN_N or code == _MAX or code == _ANY_ALL) and operands == 1:
        # [keepdims (-1, 0, 1), axes...]; any / all: [kind, keepdims, axes...]. No axis: every element; then the
        # default keepdims answers (1, 1). The default keeps the axes of a tensor of at most 2 dimensions
        var at = 1 if code == _ANY_ALL else 0
        if ni <= at:
            raise Error("a reduction takes keepdims and its axes")
        var kd = ints[at]
        if kd < -1 or kd > 1:
            raise Error("keepdims must be -1, 0 or 1")
        var mask = _reduce_mask(s, ints, at + 1, ni)
        found = True
        if ni == at + 1 and kd == -1:
            return ShapeN.matrix(1, 1)
        return rn_shape(_dims_without(s, mask, kd == 1 or (kd == -1 and s.ndim <= 2)), "reduce")
    if code == OPC_ARGMAX and operands == 1 and ni >= 3:
        # [axis, keepdims (0, 1), form]
        if s.ndim < 1:
            raise Error("argmax takes a tensor of at least one dimension")
        var mask = List[Bool](length=s.ndim, fill=False)
        mask[rn_normalize_axis(ints[0], s.ndim)] = True
        found = True
        return rn_shape(_dims_without(s, mask, ints[1] == 1), "argmax")
    if code == OPC_CONCAT and ni >= 1:
        # [axis]; any number of tensors
        if operands == 1:
            found = True
            return s
        if s.ndim < 1:
            return ShapeN.scalar()
        var axis = rn_normalize_axis(ints[0], s.ndim)
        var dims = s.dims()
        for j in range(1, operands):  # small-loop(the joined tensors)
            var other = shapes[places[j]]
            if other.ndim != s.ndim:
                raise Error("concat: the tensors' ranks differ")
            dims[axis] += other.d[axis]
        found = True
        return rn_shape(dims, "concat")
    if code == OPC_NARROW and operands == 1 and ni >= 4:
        # [axis, piece, mode, ...]: mode 0 the sizes, mode 1 the count of equal sections, mode 2 start, length, step
        if s.ndim < 1:
            return ShapeN.scalar()
        var axis = rn_normalize_axis(ints[0], s.ndim)
        var dims = s.dims()
        if ints[2] == 0:
            if ints[1] < 0 or 3 + ints[1] >= ni:
                raise Error("split: piece out of range")
            dims[axis] = ints[3 + ints[1]]
        elif ints[2] == 1:
            if ints[3] < 1 or s.d[axis] % ints[3] != 0:
                raise Error("split: not divisible into equal sections")
            dims[axis] = s.d[axis] // ints[3]
        elif ints[2] == 2 and ni == 6:
            dims[axis] = ints[4]
        else:
            return ShapeN.scalar()
        found = True
        return rn_shape(dims, "split")
    if code == OPC_PAD and operands == 1:
        # [before 0 .. before n-1, after 0 .. after n-1]
        if s.ndim < 1 or ni != 2 * s.ndim:
            raise Error("pad takes two pads for each axis")
        var dims = List[Int]()
        for a in range(s.ndim):  # small-loop(a shape's axes)
            dims.append(s.d[a] + ints[a] + ints[s.ndim + a])
        found = True
        return rn_shape(dims, "pad")
    if code == OPC_EXPAND and operands == 1 and ni >= 1:
        # [dims...]: the NumPy broadcast of the operand's shape and the dims
        found = True
        return rn_broadcast(s, rn_shape(ints, "expand"))
    if code >= _MSE and code <= _BCE_LOGITS and operands == 2 and ni >= 1:
        # [reduction: 0 mean, 1 sum, 3 none]: the terms' shape, or one number as the matrix (1, 1)
        found = True
        if ints[0] == 3:
            return s
        return ShapeN.matrix(1, 1)
    if code == OPC_LINEAR and (operands == 2 or operands == 3) and ni >= 1:
        # [activation, layout (optional: 1 the weight is (outputs, inputs))]; x's last axis is the feature axis
        var weight = shapes[places[1]]
        if weight.ndim != 2 or s.ndim < 1:
            return ShapeN.scalar()
        var outputs = weight.d[0] if (ni > 1 and ints[1] == 1) else weight.d[1]
        found = True
        if s.ndim > 2:
            return s.with_last(outputs)
        return ShapeN.matrix(s.rows(), outputs)
    # lane w1301c: the convolutions, the two pools and the class loss (what their folded forms' reshapes need)
    if (code == _CONV2D or code == _CONV1D or code == _CONV2D_ND) and (operands == 2 or operands == 3):
        var answer = _conv_answer(code, s, shapes[places[1]], ints)
        found = True
        return answer
    if (code == _MAXPOOL2D or code == _AVGPOOL2D) and operands == 1 and ni >= 2:
        # [kernel, stride] over (N, C, H, W): no padding, the size rounded down (autograd/rankn_conv.mojo `_pool_block`)
        if s.ndim != 4 or ints[0] < 1 or ints[1] < 1 or s.d[2] < ints[0] or s.d[3] < ints[0]:
            raise Error("a pool takes x (N, C, H, W) and a window that fits it")
        var dims: List[Int] = [s.d[0], s.d[1], (s.d[2] - ints[0]) // ints[1] + 1, (s.d[3] - ints[0]) // ints[1] + 1]
        found = True
        return rn_shape(dims, "pool")
    if _is_layer_pool(code) and operands == 1:
        var answer = _pool_answer(code, s, ints)
        found = True
        return answer
    if code == _CROSS_ENTROPY and operands >= 2 and ni >= 1 and s.ndim >= 2:
        # [reduction: 0 mean, 1 sum, 3 none, ...]: one number as the matrix (1, 1), or the losses in the logits'
        # leading shape (autograd/ops_api.mojo OPS_CROSS_ENTROPY: `slo_leading_shape`)
        found = True
        if ints[0] != 3:
            return ShapeN.matrix(1, 1)
        var dims = List[Int]()
        for a in range(s.ndim - 1):  # small-loop(a shape's axes)
            dims.append(s.d[a])
        return rn_shape(dims, "cross_entropy")
    return ShapeN.scalar()


def _conv_answer(code: Int, sx: ShapeN, sw: ShapeN, ints: List[Int]) raises -> ShapeN:
    """The shape of a convolution's answer from its operands' shapes and its recorded words (lane w1301c). The words
    (autograd/ops_api.mojo OPS_CONV2D: [stride, padding, groups (optional)], both axes alike, taps one apart;
    autograd/session_ops_conv.mojo: conv1d [stride, padding, dilation, groups], conv2d with per-axis words [stride h,
    stride w, padding h, padding w, dilation h, dilation w, groups]); x (N, C, spatial...), the weight (out_channels,
    C / groups, kernel...): (N, out_channels, (size + 2 padding - dilation (kernel - 1) - 1) // stride + 1 an axis).
    Raises for words the session would refuse."""
    var spatial = 1 if code == _CONV1D else 2
    if sx.ndim != spatial + 2 or sw.ndim != spatial + 2:
        raise Error("a convolution takes x and a weight of the same rank")
    if (code == _CONV2D and len(ints) < 2) or (code == _CONV1D and len(ints) != 4) or (code == _CONV2D_ND and len(ints) != 7):
        raise Error("a convolution's words are its strides, pads, tap spacings and groups")
    var dims: List[Int] = [sx.d[0], sw.d[0]]
    for a in range(spatial):  # small-loop(the spatial axes: one or two)
        var step = ints[0]
        var pad = ints[1]
        var gap = 1
        if code == _CONV1D:
            gap = ints[2]
        elif code == _CONV2D_ND:
            step = ints[a]
            pad = ints[2 + a]
            gap = ints[4 + a]
        if step < 1 or pad < 0 or gap < 1:
            raise Error("a convolution needs stride >= 1, padding >= 0 and dilation >= 1")
        var span = gap * (sw.d[2 + a] - 1) + 1
        var size = sx.d[2 + a] + 2 * pad
        if size < span:
            raise Error("a convolution's kernel is larger than its padded input")
        dims.append((size - span) // step + 1)
    return rn_shape(dims, "conv")


def _pool_answer(code: Int, s: ShapeN, ints: List[Int]) raises -> ShapeN:
    """The shape of a pool's answer from its operand's shape (N, C, spatial...) and its recorded words (lane w1341;
    autograd/session_ops_pool.mojo `pool_int_count`): a maximum's [kernel, stride, padding, dilation (one an axis each),
    ceil_mode], an average's without the dilation and with two words behind; an adaptive pool's output sizes, 0 keeping
    the input's (over one or two axes behind a word that says how many). The size of an axis is the pool's own rule
    (x_cnn/shape_words.mojo `_pool_out`). Raises for words the session would refuse."""
    var sizes_at = -1
    var axes = 1 + (code - _POOL_FIRST) // 2
    if code == _POOL_ADAPTIVE_3D:
        axes = 3
        sizes_at = 0
    elif code > _POOL_ADAPTIVE_3D:
        axes = ints[0]
        sizes_at = 1
    if s.ndim != axes + 2 or axes < 1 or axes > 3:
        raise Error("a pool takes x (N, C, ...) with the axes its words say")
    var maximum = code % 2 == 0
    if len(ints) < (sizes_at + axes if sizes_at >= 0 else (4 if maximum else 3) * axes + 1):
        raise Error("a pool's words are its windows, steps, pads and options")
    var dims: List[Int] = [s.d[0], s.d[1]]
    for a in range(axes):  # small-loop(the pooled axes: at most three)
        var size = s.d[2 + a]
        if sizes_at >= 0:
            size = ints[sizes_at + a] if ints[sizes_at + a] != 0 else size
        else:
            var gap = ints[3 * axes + a] if maximum else 1
            if ints[a] < 1 or ints[axes + a] < 1 or gap < 1:
                raise Error("a pool needs a window, a step and a tap spacing of at least 1")
            size = _pool_out(size, ints[a], ints[2 * axes + a], ints[axes + a], gap, ints[(4 if maximum else 3) * axes] != 0)
        if size < 1:
            raise Error("a pool's window does not fit its input")
        dims.append(size)
    return rn_shape(dims, "pool")


def _shape_if_said(p: OpsProgram, k: Int, shapes: List[ShapeN], known: List[Bool], values: Int, mut found: Bool) -> ShapeN:
    """`shape_of_node`, with words the session would refuse read as "not said"."""
    try:
        return shape_of_node(p, k, shapes, known, values, found)
    except:
        found = False
        return ShapeN.scalar()


def _permutation_of(rank: Int, ints: List[Int]) raises -> List[Int]:
    """The order of the axes a permute's words [mode, ...] say for a tensor of `rank` axes (autograd/ops_api.mojo
    OPS_PERMUTE: mode 0 lists every axis once, mode 1 swaps two)."""
    var order = List[Int]()
    if ints[0] == 0:
        if len(ints) - 1 != rank:
            raise Error("permute: the axes must list each of the tensor's axes once")
        var seen = List[Bool](length=rank, fill=False)
        for i in range(1, len(ints)):  # small-loop(the axes: at most 8)
            var a = rn_normalize_axis(ints[i], rank)
            if seen[a]:
                raise Error("permute: an axis is listed twice")
            seen[a] = True
            order.append(a)
        return order^
    if len(ints) < 3 or rank < 2:
        raise Error("transpose takes two axes of a tensor of at least 2 dimensions")
    for a in range(rank):  # small-loop(a shape's axes)
        order.append(a)
    var one = rn_normalize_axis(ints[1], rank)
    var other = rn_normalize_axis(ints[2], rank)
    order[one] = other
    order[other] = one
    return order^


# ---------------------------------------------------------------- the transform


struct _Mapping(Movable):
    """The mapped program under construction and what is known of each value of the source: by PLACE (the source's
    inputs, its nodes' values, then its parameters)."""
    var q: OpsProgram
    var size: Int
    var values: Int
    var bat: List[Bool]
    var known: List[Bool]
    var shapes: List[ShapeN]
    #: by place: the value's reference in q (its mapped value where `bat`)
    var at: List[Int]
    #: by place: where its units' references begin in `unit_refs` (-1: not made); `size` references each
    var unit_at: List[Int]
    var unit_refs: List[Int]
    var repeated: Int
    var sized: Bool

    def __init__(out self, var q: OpsProgram, size: Int, values: Int, places: Int):
        self.q = q^
        self.size = size
        self.values = values
        self.bat = List[Bool](length=places, fill=False)
        self.known = List[Bool](length=places, fill=False)
        self.shapes = List[ShapeN](length=places, fill=ShapeN.scalar())
        self.at = List[Int](length=places, fill=0)
        self.unit_at = List[Int](length=places, fill=-1)
        self.unit_refs = List[Int]()
        self.repeated = 0
        self.sized = False

    def place(self, rf: Int) -> Int:
        return rf if rf >= 0 else self.values - rf - 1

    def put(mut self, code: Int, args: List[Int], ints: List[Int]) raises -> Int:
        """One more node without a float word; its reference."""
        if len(self.q.code) >= VMAP_MAX_NODES:
            raise Error("ValueError: vmap: the mapped program would hold more than " + String(VMAP_MAX_NODES)
                        + " operations (an operation without a batched form is written once a unit: map fewer units a "
                        + "call, or write that part from operations that have one; Program.vmap_report names them)")
        return program_put(self.q, code, args, ints, List[Float32]())

    def reshaped(mut self, v: Int, dims: List[Int]) raises -> Int:
        """v as [-1, dims...]: the units' axis, then the per-unit dims (the rank-N reshape, mode 0: a view)."""
        if len(dims) + 1 > RN_MAX_RANK:
            raise Error("ValueError: vmap: a mapped value would have more than " + String(RN_MAX_RANK)
                        + " dimensions")
        var words: List[Int] = [0, -1]
        for i in range(len(dims)):  # small-loop(a shape's axes)
            words.append(dims[i])
        var operand: List[Int] = [v]
        return self.put(OPC_RESHAPE_N, operand, words)

    def padded(mut self, place: Int, rank: Int) raises -> Int:
        """The mapped value at `place` with per-unit rank `rank`: its own, or its dims behind new axes of length 1."""
        var s = self.shapes[place]
        if s.ndim >= rank:
            return self.at[place]
        var dims = List[Int]()
        for _ in range(rank - s.ndim):  # small-loop(the missing axes)
            dims.append(1)
        for a in range(s.ndim):  # small-loop(a shape's axes)
            dims.append(s.d[a])
        return self.reshaped(self.at[place], dims)

    def lifted(mut self, place: Int) raises -> Int:
        """The value at `place` as units: its mapped value, or, for one that depends on no mapped input, the value
        repeated `size` times along a new first axis (an unsqueeze, then an expansion where the words say its rank,
        a concatenation of `size` references otherwise). The mapped program then holds the count of units."""
        if self.bat[place]:
            return self.at[place]
        self.repeated += 1
        self.sized = True
        var operand: List[Int] = [self.at[place]]
        var front: List[Int] = [3, 0]
        var one = self.put(OPC_RESHAPE_N, operand, front)
        if self.known[place]:
            var dims: List[Int] = [self.size]
            for _ in range(self.shapes[place].ndim):  # small-loop(a shape's axes)
                dims.append(1)
            var single: List[Int] = [one]
            return self.put(OPC_EXPAND, single, dims)
        var every = List[Int](capacity=self.size)
        for _ in range(self.size):  # driver-loop: over the units (references of one node, no data)
            every.append(one)
        var axis: List[Int] = [0]
        return self.put(OPC_CONCAT, every, axis)

    def unit(mut self, place: Int, b: Int) raises -> Int:
        """Unit b of the mapped value at `place` (RULE_E): a narrow of the units' axis and a squeeze of it, both views;
        made once a value and kept, so that two nodes written a unit read the same slices, and a value RULE_E itself
        made is read where each unit was computed (its join is then read by nobody a unit)."""
        if self.unit_at[place] < 0:
            self.unit_at[place] = len(self.unit_refs)
            for u in range(self.size):  # driver-loop: over the units (two view nodes each, no data)
                var operand: List[Int] = [self.at[place]]
                var piece: List[Int] = [0, 0, 2, u, 1, 1]
                var slab = self.put(OPC_NARROW, operand, piece)
                var slab_operand: List[Int] = [slab]
                var first_axis: List[Int] = [2, 0]
                var made = self.put(OPC_RESHAPE_N, slab_operand, first_axis)
                self.unit_refs.append(made)
        return self.unit_refs[self.unit_at[place] + b]


def _node_name(p: OpsProgram, k: Int) -> String:
    """What a refusal calls node k: a function's path, else the operation's name."""
    if p.code[k] == OPC_FUNCTION and p.i_at[k + 1] - p.i_at[k] >= 5:
        try:
            var at = p.i_at[k] + 3
            return _text_at(p.ints, at, p.i_at[k + 1])
        except:
            pass  # (a damaged record: the code's name below)
    return program_op_name(p.code[k])


def _call_units(p: OpsProgram, k: Int, mut function: Int, mut flags: Int) -> Bool:
    """WHETHER A CALL MAY BE WRITTEN ONCE A UNIT (RULE_E), and into `function` and `flags` the front's id and
    description of its function (find, describe; the signature and one output's kind beside them: four questions, once
    a call node of a transform). False where the front does not answer.

    WHAT RULE_E NEEDS, AND WHY IT IS LESS THAN "repeatable" (audit w1301b, Fable, 2027-01-01; the first pass asked for
    the schema's "repeatable", which refused every solver: a row that takes an object cannot state that key, its
    object's words not being the call's, tools/ops/gen_function_schema.py `check_declared`). The mapped program holds
    the recorded call once a unit, in the units' order, each on its unit's operands: THE SAME CALLS, IN THE SAME ORDER,
    AS RUNNING THE UNMAPPED PROGRAM ON UNIT 0, THEN ON UNIT 1, AND SO ON, which is what vmap means for an operation
    without a batched form. No fact about TWO calls being ONE is used (the planner's question, which "repeatable"
    answers): each unit keeps its call. The units' nodes have the recorded node's words, so a session binds them by ONE
    plan (autograd/function_node.mojo `FnNodes.find`: a plan is found by the words' key) and an object the call makes
    from its arguments (a solver's objective from a saved program: "@make") is made once for that plan, as it is for
    the recorded node run many times; each node's ANSWER is its own run's record, never another node's (audit w1333,
    lane w1301c's doubt 32, read). What would make the units DEPEND ON
    EACH OTHER is refused, each a positive fact of the node's words or of the front:
      a tensor written ("@inplace") or an estimator's state taken ("@state")   the caller, `op_function_lifetime`
      the function reads or writes the process's state                         describe's flag (the schema's "process_state")
      the function draws: a seed or a generator among its parameters           its signature (a unit's draw has no one
                                                                               meaning: the same for all, or one each)
      its answer is an object's state, which has no units' axis                the kind of its first output
                                                                               (a FURTHER output that is one: refused
                                                                               where a node asks for it,
                                                                               `_output_is_object`)
    WHAT THE CONDITIONS DO NOT COVER (audit w1333: the counterexamples looked for, each read):
      an answer whose SHAPE depends on the unit's numbers (the steps of an adaptive integration without t_eval, a count
        of roots found): the units' answers are joined along a new axis, and a run whose units answer different shapes
        is refused by that concatenation in its own words, when it runs; nothing wrong is answered;
      a function that keeps state no flag says (a cache between calls): the units answer what a hand loop over them
        answers, in the units' order a node (node by node, where a hand loop goes unit by unit: the same for a
        function without such a state, which is every function whose row does not say "process_state")."""
    try:
        var at = p.i_at[k] + 3
        var path = _text_at(p.ints, at, p.i_at[k + 1])
        function = verify_c_function_find(path)
        flags = _flags_of(function)
        if (flags & _FUNCTION_PROCESS_STATE) != 0:
            return False
        if signature_takes_seed(verify_c_function_signature(function)):
            return False
    except:
        return False
    var kind = 0
    try:
        _ = verify_c_function_output(function, 0, kind)
    except:
        kind = 0  # (a function that answers nothing: its node's value is its token, one word a unit)
    return kind != _OUTPUT_KIND_STATE


def _output_is_object(p: OpsProgram, call: Int, output: Int) -> Bool:
    """Whether visible output `output` of the function that call node `call` names is an object's state (audit w1333):
    such an output of a call written once a unit has no units' axis to be joined along, and `_call_units` reads the
    kind of the FIRST output alone. False where the front does not answer (a part of an output, the kept output and
    the token have numbers past the visible outputs). Three questions, once a further-output node of a transform."""
    var kind = 0
    try:
        var at = p.i_at[call] + 3
        var path = _text_at(p.ints, at, p.i_at[call + 1])
        var function = verify_c_function_find(path)
        _ = verify_c_function_output(function, output, kind)
    except:
        return False
    return kind == _OUTPUT_KIND_STATE


def _split_alike(unit_rows: Int, mapped_rows: Int, columns: Int, inner: Int) -> Bool:
    """Whether a product of `unit_rows` rows and the mapped product of `mapped_rows` rows (each by `columns` columns over
    `inner` terms) fold a cell's terms in the same order: the GEMM's rule answers alike for both (sequence/gemm_split.mojo
    `gemm_split_shape`: never a split for 64 terms or fewer, and never in a `fast` build). A row count of 0: that
    product is the batched kernel's one chain (autograd/rankn_bmm.mojo), which no rule splits."""
    var unit = unit_rows > 0 and gemm_split_shape(unit_rows, columns, inner)
    var mapped = mapped_rows > 0 and gemm_split_shape(mapped_rows, columns, inner)
    return unit == mapped


def _json_text(doc: JsonDoc, node: Int, mut text: String) -> Bool:
    """Into `text` the JSON text of a value that is one number, one text, true, false or null, as
    tools/ops/gen_function_schema.py `batched_says` writes an excluded value; False for a list, a mapping and a text
    that would need an escape (no row excludes one)."""
    var kind = json_kind(doc, node)
    if kind == JSON_NULL:
        text = String("null")
        return True
    if kind == JSON_TRUE:
        text = String("true")
        return True
    if kind == JSON_FALSE:
        text = String("false")
        return True
    if kind == JSON_NUMBER:
        text = doc.text[node].copy()
        return True
    if kind != JSON_STRING:
        return False
    var bytes = doc.text[node].as_bytes()
    for i in range(len(bytes)):  # small-loop(one option's text: a word)
        if bytes[i] == 34 or bytes[i] == 92 or bytes[i] < 32 or bytes[i] > 126:
            return False
    text = "\"" + doc.text[node] + "\""
    return True


def _given_rank(doc: JsonDoc, v: Int) -> Int:
    """The axes of an array that a call's arguments hold as numbers: {"@array": .., "@shape": ..}, or lists in lists; -1 for
    any other value (a tensor of the program among them)."""
    var node = v
    if json_kind(doc, v) == JSON_OBJECT:
        node = json_member(doc, v, String("@array"))
        if node < 0:
            return -1
        var shape = json_member(doc, v, String("@shape"))
        if shape >= 0 and json_kind(doc, shape) == JSON_ARRAY:
            return json_count(doc, shape)
    if json_kind(doc, node) != JSON_ARRAY:
        return -1
    var rank = 0
    while node >= 0 and json_kind(doc, node) == JSON_ARRAY:  # small-loop(an array's axes)
        rank += 1
        node = json_item(doc, node, 0) if json_count(doc, node) > 0 else -1
    return rank


def _one_problem(m: _Mapping, doc: JsonDoc, root: Int, places: List[Int], plain: List[Int], function: Int, ask: String) raises -> Bool:
    """Whether the recorded call is given ONE problem, where its function's row says how many axes one problem's arrays have
    (lane w1341; core/function_call.mojo "rank:<name>=<r>"). A body that takes one problems' axis and no more would be
    handed two by a call that has a batch already (a program written over many problems, or a mapped program mapped again),
    and refuses it, where the call written once a unit is served, a batch a unit: False, and the caller writes it so. A
    row that states no rank takes any number of axes. "axes:any": the arrays of the call may carry axes of their own where
    each of them carries as many (cde.cdeint). An array whose per-unit shape the program's words do not say (another
    call's answer) is not known to be one problem's: False.

    A LISTED ARRAY THAT IS NOT MAPPED IS NEVER PAIRED WITH THE UNITS (lane w1344's finding). A tensor is repeated to the
    units (`_batched_call`'s `lift`). An array written into the call as numbers cannot be: a batch of its own, as long as
    there are units, would be read problem k beside unit k. So numbers are left in the one call only where the row's rank
    says that they are ONE problem's, which the body shares; any others, and a listed argument in any other form: False,
    the call once a unit. Where the row states no rank, several listed tensors must have as many axes a unit as each
    other: one with a batch of its own beside one without has its axes in the place of the units'. Two questions an
    argument."""
    var agree = verify_c_function_reads(function, ask + "axes:any") != 0
    var ahead = -1
    var beside = -1  # (no rank stated: the operand of the first listed tensor)
    for i in range(json_count(doc, root)):  # small-loop(the call's arguments)
        if json_kind(doc, json_item(doc, root, i)) == JSON_NULL:
            continue
        if verify_c_function_reads(function, ask + "array:" + doc.names[root][i]) == 0:
            continue
        var rank = verify_c_function_reads(function, ask + "rank:" + doc.names[root][i]) - 1
        var own = -1
        for j in range(len(plain)):  # small-loop(a node's operands)
            if plain[j] == i:
                own = j
        if own < 0:
            if rank < 0 or _given_rank(doc, json_item(doc, root, i)) != rank:
                return False
            continue
        if rank < 0:
            if beside < 0:
                beside = own
            elif (not m.known[places[own]] or not m.known[places[beside]]
                    or m.shapes[places[own]].ndim != m.shapes[places[beside]].ndim):
                return False
            continue
        if not m.known[places[own]]:
            return False
        var before = m.shapes[places[own]].ndim - rank
        if before < 0 or (before > 0 and not agree) or (ahead >= 0 and before != ahead):
            return False
        ahead = before
    return True


def _batched_call(mut m: _Mapping, p: OpsProgram, k: Int, places: List[Int], function: Int, own_read: Bool,
                  mut refs: List[Int]) raises -> Bool:
    """RULE_D's question for call node k, whose function declares "batched" (core/function_call.mojo FUNCTION_BATCHED):
    WHETHER THIS CALL HAS THE FORM THE FUNCTION'S BODY OF MANY PROBLEMS TAKES, by the node's own words (the JSON object
    of its arguments) and the front's answers ("@batched:<text>", `verify_c_function_reads`):
      every mapped operand is given to ONE argument, as a plain array ({"@input": j} alone), and that argument is an
        array that may carry the problems' axis; no other word of the node names that tensor;
      an operand that is not mapped is shared by the problems as it is, or, where it is such an array too, repeated to
        the units (`refs`, then: the mapped program holds the count of units); under "batched": true every operand is
        such an array; such an array written as numbers is one problem's (`_one_problem`), which the body shares;
      the call is one problem's where the body takes one problems' axis alone (`_one_problem`);
      every argument the form needs is given, none it excludes is, and no option has a value it is not served with;
      every answer of the call the program reads carries the problems' axis: the call's own value (its first output)
        where another node or an output of the program reads it, and each further output a node asks for.
    True: `refs` are the operands of the recorded node, written ONCE for all units. False: nothing was written into the
    mapped program, and the caller writes the call once a unit. Once a call node of a transform: one parse of a few
    hundred bytes and a handful of questions."""
    var stop = p.i_at[k + 1]
    var at = p.i_at[k] + 3
    var path = _text_at(p.ints, at, stop)
    _ = path.byte_length()
    if at >= stop:
        return False
    var count = p.ints[at]
    if count < 0 or count > stop - at - 1:
        return False
    var raw = List[UInt8](capacity=max(count, 1))
    for i in range(count):  # small-loop(the bytes of one node's arguments)
        raw.append(UInt8(p.ints[at + 1 + i]))
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    var operands = len(places)
    # by operand: the top-level argument that is {"@input": j} alone (-1 none), and how often any mark names tensor j
    var plain = List[Int](length=operands, fill=-1)
    var seen = List[Int](length=operands, fill=0)
    for i in range(json_count(doc, root)):  # small-loop(the call's arguments)
        var v = json_item(doc, root, i)
        var mark = json_member(doc, v, String("@input"))
        if mark >= 0 and json_count(doc, v) == 1 and json_kind(doc, mark) == JSON_NUMBER:
            var j = json_number_int(doc, mark)
            if j >= 0 and j < operands and plain[j] < 0:
                plain[j] = i
    var todo: List[Int] = [root]
    while len(todo) > 0:  # small-loop(the values of one node's arguments, each once)
        var node = todo.pop()
        for i in range(json_count(doc, node)):  # small-loop(a value's members or items)
            var v = json_item(doc, node, i)
            if json_kind(doc, node) == JSON_OBJECT and json_kind(doc, v) == JSON_NUMBER:
                var name = doc.names[node][i].as_bytes()
                if len(name) > 0 and name[0] == 64:  # "@...": a mark that names a tensor by its number
                    var j = json_number_int(doc, v)
                    if j >= 0 and j < operands:
                        seen[j] += 1
            if json_count(doc, v) > 0:
                todo.append(v)
    var ask = String("@batched:")
    var whole = verify_c_function_reads(function, ask + "whole") != 0
    if not whole and not _one_problem(m, doc, root, places, plain, function, ask):
        return False
    var lift = List[Bool](length=operands, fill=False)
    for j in range(operands):  # small-loop(a node's operands)
        var is_array = False
        if plain[j] >= 0:
            is_array = verify_c_function_reads(function, ask + "array:" + doc.names[root][plain[j]]) != 0
            if is_array and seen[j] != 1:
                return False  # (another word of the node names the same tensor: it can be repeated for neither alone)
        if m.bat[places[j]]:
            if not is_array:
                return False
        elif whole and not is_array:
            return False
        else:
            lift[j] = is_array
    if whole:
        for i in range(json_count(doc, root)):  # small-loop(the call's arguments)
            if _given_rank(doc, json_item(doc, root, i)) > 0:
                return False  # (numbers cannot be repeated to the units, and "batched": true states no rank: `_one_problem`)
    if not whole:
        var needed = verify_c_function_reads(function, ask + "needs#")
        for i in range(json_count(doc, root)):  # small-loop(the call's arguments)
            var v = json_item(doc, root, i)
            var name = doc.names[root][i].copy()
            if json_kind(doc, v) == JSON_NULL:
                # (an argument given as None is not given, unless the row excludes None itself; lane w1341)
                if verify_c_function_reads(function, ask + "unless:" + name + "=null") != 0:
                    return False
                continue
            if verify_c_function_reads(function, ask + "without:" + name) != 0:
                return False
            if verify_c_function_reads(function, ask + "needs:" + name) != 0:
                needed -= 1
            var text = String("")
            if _json_text(doc, v, text):
                if verify_c_function_reads(function, ask + "unless:" + name + "=" + text) != 0:
                    return False
            elif json_kind(doc, v) == JSON_OBJECT:
                for h in range(json_count(doc, v)):  # small-loop(the members of one mapping: a solver's options)
                    if _json_text(doc, json_item(doc, v, h), text):
                        if verify_c_function_reads(function, ask + "unless:" + name + "." + doc.names[v][h] + "="
                                                   + text) != 0:
                            return False
        if needed != 0:
            return False
    var kind = 0
    if own_read:
        if verify_c_function_reads(function, ask + "output:" + verify_c_function_output(function, 0, kind)) == 0:
            return False
    var value = p.n_in + k
    for later in range(k + 1, p.n_nodes()):  # driver-loop: over the nodes behind the call (its further outputs)
        if (p.code[later] != OPC_FUNCTION_OUTPUT or p.a_at[later + 1] - p.a_at[later] != 1
                or p.args[p.a_at[later]] != value):
            continue
        if p.i_at[later + 1] - p.i_at[later] < 1:
            return False
        # (a part of an output, the kept output and the token have numbers past the visible outputs: the front refuses
        # them, the caller reads that as "not this form")
        var named = verify_c_function_output(function, p.ints[p.i_at[later]], kind)
        if verify_c_function_reads(function, ask + "output:" + named) == 0:
            return False
    for j in range(operands):  # small-loop(a node's operands)
        if lift[j]:
            refs[j] = m.lifted(places[j])
    return True


def _each_unit(mut m: _Mapping, p: OpsProgram, k: Int, places: List[Int]) raises -> Int:
    """RULE_E for node k: the node once a unit on that unit's operands, the answers joined along a new first axis. The
    units' references are kept for the nodes that read this value a unit."""
    var operands = len(places)
    if len(m.q.code) + m.size * (2 * operands + 2) > VMAP_MAX_NODES:
        raise Error("ValueError: vmap: " + _node_name(p, k) + " has no batched form, so it is written once a unit, and "
                    + String(m.size) + " units of it are more than a program holds (" + String(VMAP_MAX_NODES)
                    + " operations): map fewer units a call")
    var value = p.n_in + k
    var made = List[Int](capacity=m.size)
    for b in range(m.size):  # driver-loop: over the units (the node's words once each, no data)
        var args = List[Int](capacity=operands)
        for j in range(operands):  # small-loop(a node's operands)
            if m.bat[places[j]]:
                var of_unit = m.unit(places[j], b)
                args.append(of_unit)
            else:
                args.append(m.at[places[j]])
        made.append(program_copy_node(p, k, m.q, args))
    if len(m.q.code) > VMAP_MAX_NODES:
        raise Error("ValueError: vmap: the mapped program would hold more than " + String(VMAP_MAX_NODES) + " operations")
    m.unit_at[value] = len(m.unit_refs)
    var joined = List[Int](capacity=m.size)
    for b in range(m.size):  # driver-loop: over the units (one view node each, no data)
        m.unit_refs.append(made[b])
        var operand: List[Int] = [made[b]]
        var front: List[Int] = [3, 0]
        joined.append(m.put(OPC_RESHAPE_N, operand, front))
    m.sized = True
    var axis: List[Int] = [0]
    return m.put(OPC_CONCAT, joined, axis)


def _refuse(p: OpsProgram, k: Int, why: String) -> Error:
    return Error("ValueError: vmap: node " + String(k) + ", " + _node_name(p, k) + ": " + why)


def _mapped_node(mut m: _Mapping, p: OpsProgram, k: Int, places: List[Int], stamps: List[Int], more: List[Bool],
                 own_read: List[Bool], rules: List[Int], mut rule: Int, mut exact: Bool) raises -> Int:
    """Node k of the source, at least one of whose operands is mapped, written into the mapped program by its rule
    (the module note); its reference there. `rule`: the rule taken; `rules`: the rules of the nodes before it;
    `more`, `own_read`: by node, whether a further output of that call is asked for, and whether its own value is read
    by a node that is no such output or by the program's outputs. `exact` (handed in True; audit w1333): set False
    where a unit of the mapped value may differ in bits from the recorded node's answer on that unit (the module note's
    BITS, for these shapes and this count of units: `VmapResult.exact`)."""
    var code = p.code[k]
    var operands = len(places)
    var ni = p.i_at[k + 1] - p.i_at[k]
    var ints = List[Int]()
    for i in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(a node's integer words)
        ints.append(p.ints[i])
    var value = p.n_in + k
    var all_known = True
    for j in range(operands):  # small-loop(a node's operands)
        all_known = all_known and m.known[places[j]]
    var refs = List[Int]()
    for j in range(operands):  # small-loop(a node's operands)
        refs.append(m.at[places[j]])
    var x = places[0] if operands > 0 else 0

    # ---- RULE_A: maps, pairs, where
    if _is_map(code, operands):
        rule = RULE_A
        return program_copy_node(p, k, m.q, refs)
    if all_known and (_is_pair(code, operands) or (code == OPC_WHERE and operands == 3)):
        var rank = 0
        for j in range(operands):  # small-loop(a node's operands)
            rank = max(rank, m.shapes[places[j]].ndim)
        for j in range(operands):  # small-loop(a node's operands)
            if m.bat[places[j]]:
                refs[j] = m.padded(places[j], rank)
        rule = RULE_A
        return program_copy_node(p, k, m.q, refs)

    # ---- RULE_B: the operation's own axes
    if all_known and (code == OPC_MATMUL or code == OPC_MATMUL_N) and operands == 2:
        # A mapped one-dimensional operand is made the row (1, k) or the column (k, 1) torch.matmul reads it as; a
        # mapped operand with fewer leading axes than the other gets them behind the units' axis; the product's own
        # leading axes then broadcast the units' axis against an unmapped operand. The per-unit answer's shape
        # (`_matmul_shape`) is restored where a row or a column was made.
        var sa = m.shapes[places[0]]
        var sb = m.shapes[places[1]]
        if sa.ndim >= 1 and sb.ndim >= 1:
            var answer = _matmul_shape(sa, sb)
            var lead = max(max(sa.ndim, 2), max(sb.ndim, 2)) - 2
            var squeezed = False
            for j in range(2):  # small-loop(the two operands)
                if not m.bat[places[j]]:
                    continue
                var s = m.shapes[places[j]]
                var dims = List[Int]()
                var mine = max(s.ndim, 2) - 2
                for _ in range(lead - mine):  # small-loop(the missing leading axes)
                    dims.append(1)
                if s.ndim == 1:
                    squeezed = True
                    if j == 0:
                        dims.append(1)
                        dims.append(s.d[0])
                    else:
                        dims.append(s.d[0])
                        dims.append(1)
                else:
                    for a in range(s.ndim):  # small-loop(a shape's axes)
                        dims.append(s.d[a])
                if s.ndim == 1 or lead > mine:
                    refs[j] = m.reshaped(m.at[places[j]], dims)
            var product = program_copy_node(p, k, m.q, refs)
            rule = RULE_B
            # THE BITS OF THIS PRODUCT (audit w1333; the module note): a second operand of at most two dimensions is
            # the 2-D GEMM on the first one's matrix view (autograd/rankn_bmm.mojo `rankn_matmul`), whose fold's order
            # the launch decides from its rows; any other product is the batched kernel's one chain. A product with
            # words of its own (a half-precision product) is not read here: said not to be exact
            var inner = sa.d[sa.ndim - 1]
            var columns = 1 if sb.ndim == 1 else sb.d[sb.ndim - 1]
            var unit_rows = sa.count() // inner if (sb.ndim <= 2 and inner > 0) else 0
            var mapped_rows = unit_rows * m.size if not m.bat[places[1]] else 0
            exact = ni == 0 and _split_alike(unit_rows, mapped_rows, columns, inner)
            if squeezed:
                return m.reshaped(product, answer.dims())
            return product
    if m.known[x] and operands == 1:
        var s = m.shapes[x]
        if code == OPC_TRANSPOSE and s.ndim >= 2:
            # the last two axes: the recorded node
            rule = RULE_B
            return program_copy_node(p, k, m.q, refs)
        if code == OPC_RESHAPE or code == OPC_RESHAPE_N:
            # every form (a matrix, new dims, a flatten, a squeeze, an unsqueeze) is the per-unit answer's dims behind
            # the units' axis
            var found = False
            var answer = _shape_if_said(p, k, m.shapes, m.known, m.values, found)
            if found:
                rule = RULE_B
                return m.reshaped(refs[0], answer.dims())
        if code == OPC_PERMUTE and ni >= 1:
            # the recorded order, one axis on, behind the units' axis
            var order = _permutation_of(s.ndim, ints)
            if s.ndim + 1 > RN_MAX_RANK:
                raise _refuse(p, k, "a mapped value would have more than 8 dimensions")
            var words: List[Int] = [0, 0]
            for a in range(s.ndim):  # small-loop(a shape's axes)
                words.append(order[a] + 1)
            rule = RULE_B
            return m.put(OPC_PERMUTE, refs, words)
        if (code == OPC_SUM or code == OPC_MEAN) and ni >= 1 and ints[0] >= -1 and ints[0] <= 1:
            # the matrix view (rows, cols) of each unit, then the rank-N sum over its rows (axis 1), its columns
            # (axis 2) or both, the reduced axes kept: [units, 1, cols], [units, rows, 1], [units, 1, 1]
            var view = refs[0]
            if s.ndim != 2:
                var matrix: List[Int] = [s.rows(), s.cols()]
                view = m.reshaped(refs[0], matrix)
            var over = -1 if (ints[0] == 0 and s.ndim == 1) else ints[0]  # (axis 0 of a (k,): every element)
            var words: List[Int] = [1]
            if over != 1:
                words.append(1)
            if over != 0:
                words.append(2)
            var operand: List[Int] = [view]
            rule = RULE_B
            var folded = m.put(OPC_SUM_N if code == OPC_SUM else OPC_MEAN_N, operand, words)
            if over == 1 and s.ndim >= 3:
                # (the unit's answer keeps its leading dims: `shape_of_node`; the same words)
                return m.reshaped(folded, s.with_last(1).dims())
            return folded
        if code == OPC_SUM_N or code == OPC_MEAN_N or code == _MAX or code == _ANY_ALL:
            # explicit axes, one on, and explicit keepdims: what the recorded words mean for a unit (`shape_of_node`),
            # so that no default is read against the mapped tensor's rank
            var at = 1 if code == _ANY_ALL else 0
            var found = False
            var answer = _shape_if_said(p, k, m.shapes, m.known, m.values, found)
            if found:
                var kd = ints[at]
                var mask = _reduce_mask(s, ints, at + 1, ni)
                var keep = kd == 1 or (kd == -1 and s.ndim <= 2)
                var whole = ni == at + 1 and kd == -1  # (every element, the default: a (1, 1) answer a unit)
                var words = List[Int]()
                if code == _ANY_ALL:
                    words.append(ints[0])
                var operand: List[Int] = [refs[0]]
                if s.ndim == 0:
                    # one number a unit: the fold of its one term, over an axis of length 1 behind the units'
                    var beside: List[Int] = [1]
                    operand[0] = m.reshaped(refs[0], beside)
                    words.append(0)
                    words.append(1)
                else:
                    words.append(0 if whole else (1 if keep else 0))
                    for a in range(s.ndim):  # small-loop(a shape's axes)
                        if mask[a]:
                            words.append(a + 1)
                var reduced = m.put(code, operand, words)
                rule = RULE_B
                if whole or s.ndim == 0:
                    return m.reshaped(reduced, answer.dims())
                return reduced
        if (code == _SOFTMAX_N or code == _LOG_SOFTMAX_N or code == _CUMSUM or code == OPC_ARGMAX
                or code == OPC_NARROW) and ni >= 1 and s.ndim >= 1:
            # the first word is the axis: normalized for a unit, one on
            ints[0] = rn_normalize_axis(ints[0], s.ndim) + 1
            rule = RULE_B
            return m.put(code, refs, ints)
        if code == OPC_PAD and s.ndim >= 1 and ni == 2 * s.ndim:
            # no pad before or after the units' axis
            var words: List[Int] = [0]
            for a in range(s.ndim):  # small-loop(a shape's axes)
                words.append(ints[a])
            words.append(0)
            for a in range(s.ndim):  # small-loop(a shape's axes)
                words.append(ints[s.ndim + a])
            rule = RULE_B
            return program_copy_words(p, k, m, refs, words)
        if code == OPC_EXPAND and ni >= 1:
            # the per-unit broadcast behind the count of units (the expansion's words are a shape: the mapped
            # program holds the count)
            var found = False
            var answer = _shape_if_said(p, k, m.shapes, m.known, m.values, found)
            if found:
                var words: List[Int] = [m.size]
                for a in range(answer.ndim):  # small-loop(a shape's axes)
                    words.append(answer.d[a])
                var operand: List[Int] = [m.padded(x, answer.ndim)]
                m.sized = True
                rule = RULE_B
                return m.put(OPC_EXPAND, operand, words)
        if (code == _SOFTMAX or code == _LOG_SOFTMAX) and s.ndim >= 1:
            # along the last axis: the recorded node
            rule = RULE_B
            return program_copy_node(p, k, m.q, refs)
    if all_known and (code == _LAYER_NORM or code == _RMS_NORM or code == OPC_LINEAR) and operands >= 2:
        # the last axis is the feature axis and the leading ones are the operation's own: the recorded node, where the
        # weights are not mapped
        var weights_mapped = False
        for j in range(1, operands):  # small-loop(a node's operands)
            weights_mapped = weights_mapped or m.bat[places[j]]
        var s = m.shapes[x]
        if m.bat[x] and not weights_mapped and s.ndim >= 1:
            var layer = program_copy_node(p, k, m.q, refs)
            rule = RULE_B
            if code == OPC_LINEAR:
                # (audit w1333: the layer's product is one GEMM of the matrix view's rows by the outputs over the
                # inputs: the module note's BITS, for these shapes)
                var features = s.d[s.ndim - 1]
                var sw_shared = m.shapes[places[1]]
                if features > 0 and sw_shared.ndim == 2:
                    var unit_rows = s.count() // features
                    exact = _split_alike(unit_rows, unit_rows * m.size, sw_shared.count() // features, features)
            if code == OPC_LINEAR and s.ndim == 1:
                # a unit of one dimension answers the matrix (1, outputs): its row axis behind the units'
                var found = False
                var answer = _shape_if_said(p, k, m.shapes, m.known, m.values, found)
                if not found:
                    raise _refuse(p, k, "the weight is no matrix")
                return m.reshaped(layer, answer.dims())
            return layer
        if weights_mapped and s.ndim >= 1 and s.ndim + 1 <= RN_MAX_RANK and code != OPC_LINEAR:
            # LAYER_NORM AND RMS_NORM WITH MAPPED WEIGHTS (lane w1341), from their own parts: a row's normalization by the
            # recorded node with weights of 1 (and a bias of -0.0, which leaves every word as it is), then the units'
            # weights and biases as elementwise operations. The kernel's own operations in its own order (sequence/
            # layernorm.mojo `op_ln_fwd`: times the weight, plus the bias), on stored intermediates
            var features = s.d[s.ndim - 1]
            var none = List[Int]()
            var one_row: List[Int] = [1, features]
            var ones: List[Float32] = [Float32(1.0)]
            var nothing: List[Float32] = [Float32(-0.0)]
            var plain: List[Int] = [refs[0], program_put(m.q, _FULL, none, one_row, ones)]
            if code == _LAYER_NORM:
                plain.append(program_put(m.q, _FULL, none, one_row, nothing))
            var laid = program_copy_words(p, k, m, plain, ints)
            for j in range(1, operands):  # small-loop(the weight, then the bias)
                var row = refs[j]
                if m.bat[places[j]]:
                    var dims = List[Int](length=s.ndim, fill=1)
                    dims[s.ndim - 1] = features
                    row = m.reshaped(refs[j], dims)
                var pair: List[Int] = [laid, row]
                laid = m.put(_MUL if j == 1 else _ADD, pair, List[Int]())
            rule = RULE_B
            # (a normalized word that is subnormal may be flushed where it is stored: not said to be exact)
            exact = False
            return m.reshaped(laid, s.dims())
    if all_known and code == OPC_LINEAR and (operands == 2 or operands == 3) and ni >= 1 and ints[0] >= 0 and ints[0] <= 4:
        # A LINEAR LAYER WITH A MAPPED WEIGHT OR BIAS (an ensemble of models; lane w1301b): the layer written from its
        # own parts, each with an axis for the units: the product x @ M of the batched kernel (M the weight as
        # (inputs, outputs): the recorded layout word 1 says the weight is (outputs, inputs), so its last two axes are
        # exchanged, a view), the bias added, the activation as its own operation. The same operations in the same
        # order as the fused layer's (the product's chain, k ascending, where K is at most 64: the module note; then
        # the bias, then the activation), on stored intermediates.
        var sx = m.shapes[x]
        var sw = m.shapes[places[1]]
        if sx.ndim >= 1 and sx.ndim <= 2 and sw.ndim == 2:
            var rows = sx.d[0] if sx.ndim == 2 else 1
            var w = refs[1]
            if ni > 1 and ints[1] == 1:
                var turned: List[Int] = [w]
                w = m.put(OPC_TRANSPOSE, turned, List[Int]())
            var fed = refs[0]
            if m.bat[x]:
                var as_rows: List[Int] = [rows, sx.d[sx.ndim - 1]]
                fed = m.reshaped(refs[0], as_rows)
            elif sx.ndim == 1:
                var one_row: List[Int] = [0, 1, sx.d[0]]
                var operand: List[Int] = [refs[0]]
                fed = m.put(OPC_RESHAPE_N, operand, one_row)
            var pair: List[Int] = [fed, w]
            var value_of = m.put(OPC_MATMUL_N, pair, List[Int]())
            var outputs = sw.d[0] if (ni > 1 and ints[1] == 1) else sw.d[1]
            if not m.bat[places[1]]:
                # (the weight is shared and the bias mapped: the product has no units' axis yet where x has none)
                if not m.bat[x]:
                    var lead: List[Int] = [3, 0]
                    var single: List[Int] = [value_of]
                    value_of = m.put(OPC_RESHAPE_N, single, lead)
            if operands == 3:
                var bias = refs[2]
                if m.bat[places[2]]:
                    var as_row: List[Int] = [1, outputs]
                    bias = m.reshaped(refs[2], as_row)
                var sum_of: List[Int] = [value_of, bias]
                value_of = m.put(_ADD, sum_of, List[Int]())
            if ints[0] != 0:
                var acted: List[Int] = [value_of]
                value_of = m.put(_RELU + ints[0] - 1 if ints[0] <= 3 else _SOFTMAX, acted, List[Int]())
            rule = RULE_B
            # (audit w1333, BITS: the unit's fused product is one GEMM of `rows` rows; the mapped one is the batched
            # kernel's chain where the weight is mapped, else a GEMM of the rows x is mapped to. Beside that order, the
            # parts add the bias to the STORED product, which the store flushes where it is subnormal, and the fused
            # layer to the accumulator in its register: a word differs there only where the product is subnormal and
            # the bias is within 2^24 of it in size, and nowhere else)
            var product_rows = 0
            if not m.bat[places[1]]:
                product_rows = rows * m.size if m.bat[x] else rows
            exact = _split_alike(rows, product_rows, outputs, sx.d[sx.ndim - 1])
            var laid: List[Int] = [rows, outputs]
            return m.reshaped(value_of, laid)
    if (all_known and code >= _MSE and code <= _BCE_LOGITS and operands == 2 and ni >= 1
            and (ints[0] == 0 or ints[0] == 1 or ints[0] == 3)):
        # AN ELEMENTWISE LOSS, REDUCED A UNIT (lane w1301b): the loss of every term with reduction 'none' on the units
        # as the rows of a matrix (units, terms), then the unit's own reduction along the columns: the terms' sum is
        # the tape's fold of each row, the same blocks in the same order as the loss's own fold of one unit's terms
        # (autograd/fold.mojo `loss_fold`: "the same word as the terms launch then blocked_fold"): the same bits a unit.
        # A loss with reduction 'none' of a matrix a unit keeps its terms. Any other form is written once a unit.
        var sx = m.shapes[x]
        var sy = m.shapes[places[1]]
        var same = sx.ndim == sy.ndim and sx.ndim >= 1 and sx.ndim <= 2
        for a in range(sx.ndim if same else 0):  # small-loop(a shape's axes)
            same = same and sx.d[a] == sy.d[a]
        if same and (ints[0] != 3 or sx.ndim == 2):
            var terms: List[Int] = [sx.count()]
            var both = List[Int]()
            for j in range(2):  # small-loop(the prediction and the target)
                var as_units = m.lifted(places[j])
                var as_rows = m.reshaped(as_units, terms)
                both.append(as_rows)
            var none: List[Int] = [3]
            var each = program_copy_words(p, k, m, both, none)
            rule = RULE_B
            if ints[0] == 3:
                return m.reshaped(each, sx.dims())
            var along: List[Int] = [1, 1]
            var operand: List[Int] = [each]
            var reduced = m.put(OPC_MEAN_N if ints[0] == 0 else OPC_SUM_N, operand, along)
            # (the unit's answer: the program's recorded shape of it where it is an output, else the loss's (1, 1))
            var one: List[Int] = [1, 1]
            if m.known[value]:
                one = m.shapes[value].dims()
            return m.reshaped(reduced, one)
    if code == OPC_CONCAT and ni >= 1 and all_known and m.shapes[x].ndim >= 1:
        # the axis one on; a tensor that is not mapped is repeated to the units
        for j in range(operands):  # small-loop(the joined tensors)
            refs[j] = m.lifted(places[j])
        ints[0] = rn_normalize_axis(ints[0], m.shapes[x].ndim) + 1
        rule = RULE_B
        return m.put(code, refs, ints)
    var convolves = code == _CONV2D or code == _CONV1D or code == _CONV2D_ND
    if all_known and convolves and (operands == 2 or operands == 3) and (m.bat[places[1]] or m.bat[places[operands - 1]]):
        # A CONVOLUTION WITH A MAPPED KERNEL OR BIAS (lane w1341): ONE GROUPED CONVOLUTION, the units in the channels: x
        # (units, N, C, ...) read as (N, units * C, ...) (a permutation and a view; an x that is not mapped is repeated to
        # the units), the kernels (units, O, C / groups, ...) as (units * O, C / groups, ...), the biases as (units * O,),
        # units * groups groups: unit b's outputs see unit b's channels alone. The answer (N, units * O, ...) is read back
        # as (N, units, O, ...) and the units' axis put first. The operation's own kernels: a grouped convolution's product
        # is the batched kernel's one chain a word, so a unit's bits are the unmapped convolution's where that is grouped
        # itself or its product does not split (the module note, A PRODUCT OF MATRICES)
        var s = m.shapes[x]
        var sk = m.shapes[places[1]]
        var found = False
        var answer = _shape_if_said(p, k, m.shapes, m.known, m.values, found)
        if found and s.ndim >= 3 and s.ndim + 1 <= RN_MAX_RANK and answer.d[1] > 0:
            var at_groups = 2 if code == _CONV2D else (3 if code == _CONV1D else 6)
            var words = ints.copy()
            if len(words) == at_groups:
                words.append(1)  # (conv2d's groups word is written where it is not 1)
            var own_groups = words[at_groups]
            words[at_groups] = own_groups * m.size
            var fed = m.lifted(x)
            var channels_first: List[Int] = [0, 1, 0]
            for a in range(2, s.ndim + 1):  # small-loop(a shape's axes)
                channels_first.append(a)
            var operand: List[Int] = [fed]
            fed = m.put(OPC_PERMUTE, operand, channels_first)
            var wide = List[Int]()
            for a in range(1, s.ndim):  # small-loop(a shape's axes)
                wide.append(s.d[a] * (m.size if a == 1 else 1))
            fed = m.reshaped(fed, wide)
            var kernels = m.lifted(places[1])
            var taps = List[Int]()
            for a in range(1, sk.ndim):  # small-loop(a shape's axes)
                taps.append(sk.d[a])
            kernels = m.reshaped(kernels, taps)
            var given: List[Int] = [fed, kernels]
            if operands == 3:
                var biases = m.lifted(places[2])
                given.append(m.reshaped(biases, List[Int]()))
            var grouped = program_copy_words(p, k, m, given, words)
            var apart: List[Int] = [m.size, answer.d[1]]
            for a in range(2, answer.ndim):  # small-loop(a shape's axes)
                apart.append(answer.d[a])
            var by_sample = m.reshaped(grouped, apart)
            var back: List[Int] = [by_sample]
            m.sized = True
            rule = RULE_B
            if own_groups == 1 and m.size > 1:
                exact = _split_alike(answer.count() // answer.d[1], 0, sk.d[0], sk.count() // sk.d[0])
            return m.put(OPC_PERMUTE, back, channels_first)
    if all_known and m.bat[x] and (convolves or code == _MAXPOOL2D or code == _AVGPOOL2D or _is_layer_pool(code)):
        # A CONVOLUTION AND A POOL, THE UNITS FOLDED INTO THE OPERATION'S OWN BATCH AXIS (lane w1301c): x (units, N, C,
        # ...) read as (units * N, C, ...) (a view), the recorded node once on it with the weight and the bias as they
        # are (not mapped: the branch above has a mapped one), and its answer read as
        # (units, N, out_channels, ...) (a view): the answer's shape is `shape_of_node`'s. One im2col, one product and
        # one output launch for all units where the form written once a unit has three a unit. BITS: the module note.
        var others = False
        for j in range(1, operands):  # small-loop(a node's operands)
            others = others or m.bat[places[j]]
        var s = m.shapes[x]
        var found = False
        var answer = _shape_if_said(p, k, m.shapes, m.known, m.values, found)
        if found and not others and s.ndim >= 3:
            var inner = List[Int]()
            for a in range(1, s.ndim):  # small-loop(a shape's axes)
                inner.append(s.d[a])
            refs[0] = m.reshaped(refs[0], inner)
            var folded = program_copy_node(p, k, m.q, refs)
            rule = RULE_B
            if convolves:
                # (audit w1333, BITS: an ungrouped convolution's product is one GEMM of N OH OW rows by the output
                # channels over C KH KW terms; a grouped one is the batched kernel's chain, the same a unit)
                var groups = 1
                if code == _CONV2D and ni > 2:
                    groups = ints[2]
                elif code == _CONV1D:
                    groups = ints[3]
                elif code == _CONV2D_ND:
                    groups = ints[6]
                var sk = m.shapes[places[1]]
                if groups == 1 and sk.d[0] > 0:
                    var unit_rows = answer.count() // answer.d[1]
                    exact = _split_alike(unit_rows, unit_rows * m.size, sk.d[0], sk.count() // sk.d[0])
            return m.reshaped(folded, answer.dims())
    # lane w1341: with ignore_index or class weights (the same ones for every unit) a row's loss is still made from that row
    # (0 where it is ignored, its class's weight in it), so 'none' and 'sum' are folded too. A 'mean' without class weights
    # (Session.cross_entropy's DEFAULT gives ignore_index -100) is a unit's sum over its count of kept rows, which float
    # codes say by a comparison; with class weights, or ids, the divisor is not said by such an operation: once a unit
    var optioned = code == _CROSS_ENTROPY and ni >= 4 and (ints[1] != 0 or ints[3] != 0)
    var weighed = optioned and ints[3] != 0 and operands == 3 and not m.bat[places[2]]
    var counted = (optioned and ints[0] == 0 and ints[3] == 0 and abs(ints[2]) < 16777216 and places[1] < p.n_in
                   and p.in_kinds[places[1]] == PROGRAM_IN_FLOAT)
    if (all_known and code == _CROSS_ENTROPY and (operands == 2 or weighed) and ni >= 1
            and ((ints[0] == 0 and (not optioned or counted)) or ints[0] == 1 or ints[0] == 3)):
        # THE CLASS LOSS, THE UNITS FOLDED INTO ITS ROWS (lane w1301c): cross_entropy of logits (rows, classes) a unit
        # against one class code a row (float codes or ids). The logits as
        # (units * rows, classes) and the codes as (units * rows, 1) (views), the loss with reduction 'none' (one
        # launch of rows for all units), then the unit's own reduction along its rows, as an elementwise loss above.
        # BITS: the module note.
        var sz = m.shapes[x]
        var sc = m.shapes[places[1]]
        if sz.ndim >= 2 and sc.count() * sz.d[sz.ndim - 1] == sz.count():
            var classes: List[Int] = [sz.d[sz.ndim - 1]]
            var one_code: List[Int] = [1]
            var logits_units = m.lifted(x)
            var codes_units = m.lifted(places[1])
            var logits_rows = m.reshaped(logits_units, classes)
            var codes_rows = m.reshaped(codes_units, one_code)
            var both: List[Int] = [logits_rows, codes_rows]
            if weighed:
                both.append(refs[2])
            var words = ints.copy()
            words[0] = 3
            var each = program_copy_words(p, k, m, both, words)
            rule = RULE_B
            if ints[0] == 3:
                var leading = List[Int]()
                for a in range(sz.ndim - 1):  # small-loop(a shape's axes)
                    leading.append(sz.d[a])
                return m.reshaped(each, leading)
            # (audit w1333, BITS: reduced a unit, float codes fold as the fused node does; ids fold their rows and
            # classes in one sum there and a row then the rows here. A codes operand that is no float input of the
            # program is not known to hold float codes: said not to be exact)
            # (lane w1341: with an option the unmapped loss may take the general class loss: said not to be exact)
            exact = not optioned and places[1] < p.n_in and p.in_kinds[places[1]] == PROGRAM_IN_FLOAT
            var by_unit: List[Int] = [sc.count()]
            var laid = m.reshaped(each, by_unit)
            var along: List[Int] = [1, 1]
            var operand: List[Int] = [laid]
            var reduced = m.put(OPC_MEAN_N if ints[0] == 0 else OPC_SUM_N, operand, along)
            var one: List[Int] = [1, 1]
            if m.known[value]:
                one = m.shapes[value].dims()
            if counted:
                # over the kept rows alone: the mean over all rows, over the share of them that is kept (every row
                # ignored: 0 / 0, no number, as the loss itself)
                var no_operand = List[Int]()
                var number: List[Int] = [1, 1]
                var ignored: List[Float32] = [Float32(ints[2])]
                var pair: List[Int] = [codes_rows, program_put(m.q, _FULL, no_operand, number, ignored)]
                var differs: List[Int] = [_COMPARE_NE]
                var kept = m.put(OPC_COMPARE, pair, differs)
                var kept_of: List[Int] = [m.reshaped(kept, by_unit)]
                var quotient: List[Int] = [reduced, m.put(OPC_MEAN_N, kept_of, along)]
                reduced = m.put(_DIV, quotient, no_operand)
            return m.reshaped(reduced, one)

    # ---- a call of a public function
    if code == OPC_FUNCTION_OUTPUT and operands == 1 and places[0] >= p.n_in and places[0] < m.values:
        # one more output of a call: as its call was mapped (a call written once a unit: this node once a unit, each
        # on its own call)
        if rules[places[0] - p.n_in] == RULE_E:
            if ni >= 1 and _output_is_object(p, places[0] - p.n_in, ints[0]):
                # (audit w1333: `_call_units` read the kind of the call's FIRST output alone; an object answered as a
                # further output of a call written once a unit would be joined as if it were numbers)
                raise _refuse(p, places[0] - p.n_in, "its output " + String(ints[0]) + ", which the program reads, is an "
                              + "object, and an object has no axis for the units: a call written once a unit answers "
                              + "arrays alone (read the object's arrays in the program, or map the part before the call)")
            var parts = List[Int](capacity=m.size)
            var made = List[Int](capacity=m.size)
            for b in range(m.size):  # driver-loop: over the units (the node's words once each, no data)
                var call: List[Int] = [m.unit_refs[m.unit_at[places[0]] + b]]
                made.append(program_copy_node(p, k, m.q, call))
            m.unit_at[value] = len(m.unit_refs)
            for b in range(m.size):  # driver-loop: over the units (one view node each, no data)
                m.unit_refs.append(made[b])
                var operand: List[Int] = [made[b]]
                var front: List[Int] = [3, 0]
                parts.append(m.put(OPC_RESHAPE_N, operand, front))
            var axis: List[Int] = [0]
            rule = RULE_E
            return m.put(OPC_CONCAT, parts, axis)
        rule = RULE_D
        return program_copy_node(p, k, m.q, refs)
    if code == OPC_FUNCTION:
        var function = 0
        var flags = 0
        if (ni < 5 or op_function_lifetime(p.ints, p.i_at[k], p.i_at[k + 1]) == OPL_UNDECLARED
                or not _call_units(p, k, function, flags)):
            raise _refuse(p, k, "a call is mapped where it writes no tensor and takes no estimator's state, and its "
                          + "function neither draws (no seed or generator among its parameters) nor reads or writes "
                          + "the process's state nor answers an object: this one does, or this library does not know "
                          + "the function, so its units are not known to be independent")
        comptime if GRAPH_FUNCTION_POINTS:
            # (the planner's own stamp: an elementwise call is taken as one node for all units only where its arguments
            # name nothing but what the function reads)
            var strict = stamps[k] if k < len(stamps) else 0
            if (strict & OPN_ELEMENTWISE) != 0 and not more[k]:
                var each = True
                for j in range(operands):  # small-loop(a node's operands)
                    if not m.bat[places[j]] and not (m.known[places[j]] and m.shapes[places[j]].count() == 1):
                        each = False
                if each:
                    rule = RULE_C
                    return program_copy_node(p, k, m.q, refs)
        if (flags & FUNCTION_BATCHED) != 0:
            # the function's own body of many problems, where this call has the form it takes: ONE call for all units
            var fits = False
            try:
                fits = _batched_call(m, p, k, places, function, own_read[k], refs)
            except:
                fits = False  # (words the front or the reader of the arguments does not take: not this form)
            if fits:
                rule = RULE_D
                return program_copy_node(p, k, m.q, refs)
        rule = RULE_E
        return _each_unit(m, p, k, places)

    # ---- RULE_E: every other repeatable tensor operation that writes no operand
    var first_word = ints[0] if ni > 0 else 0
    if ((op_declares(code) & OPD_REPEATABLE) != 0
            and op_lifetime(code, operands, p.f_at[k + 1] - p.f_at[k], first_word) != OPL_UNDECLARED):
        rule = RULE_E
        return _each_unit(m, p, k, places)
    raise _refuse(p, k, "it has no batched form and does not declare that equal operands give equal answers (it "
                  + "draws, writes an operand, carries state or runs a program of its own), so its units are not "
                  + "known to be independent")


def program_copy_words(p: OpsProgram, k: Int, mut m: _Mapping, refs: List[Int], words: List[Int]) raises -> Int:
    """Node k on `refs` with the integer words `words` and its own float words (a pad's value, a Huber loss's delta)."""
    if len(m.q.code) >= VMAP_MAX_NODES:
        raise Error("ValueError: vmap: the mapped program would hold more than " + String(VMAP_MAX_NODES) + " operations")
    var floats = List[Float32]()
    for i in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(a node's float words)
        floats.append(p.fs[i])
    return program_put(m.q, p.code[k], refs, words, floats)


def _with_axis(s: ShapeN, axis: Int, size: Int) raises -> ShapeN:
    """s with one more axis of `size` at `axis`."""
    var dims = List[Int]()
    for a in range(s.ndim + 1):  # small-loop(a shape's axes)
        if a == axis:
            dims.append(size)
        if a < s.ndim:
            dims.append(s.d[a])
    return rn_shape(dims, "vmap")


def program_vmap(p: OpsProgram, in_axes: List[Int], out_axes: List[Int], size: Int, basis: Int = -1) raises -> VmapResult:
    """THE TRANSFORM (the module note). `in_axes`: one word an input of p: the axis of the mapped input that holds the
    units (negative: from the end), or VMAP_UNMAPPED. `out_axes`: one word an output: where the units' axis stands in
    the mapped output. `size`: the count of units (JAX's axis_size; where a caller gives none, program_vmap_open.mojo
    reads it from a run's arrays and calls this then).
    `basis` >= 0: that input of p is no input of the result; its units are the rows of the identity matrix of its
    element count, which `size` must equal."""
    if len(in_axes) != p.n_in:
        raise Error("ValueError: vmap: in_axes names " + String(len(in_axes)) + " inputs; the program takes "
                    + String(p.n_in))
    if len(out_axes) != len(p.outs):
        raise Error("ValueError: vmap: out_axes names " + String(len(out_axes)) + " outputs; the program answers "
                    + String(len(p.outs)))
    if size < 1:
        raise Error("ValueError: vmap: axis_size must be at least 1, got " + String(size))
    var n = p.n_nodes()
    var values = p.n_values()
    var q = program_like(p)
    q.n_in = p.n_in - (1 if basis >= 0 else 0)
    var m = _Mapping(q^, size, values, values + len(p.params))
    for k in range(p.n_in):  # small-loop(the program's inputs)
        m.known[k] = True
        m.shapes[k] = p.in_shapes[k]
        if k == basis:
            continue
        var shape = p.in_shapes[k]
        if in_axes[k] != VMAP_UNMAPPED:
            shape = _with_axis(shape, rn_normalize_axis(in_axes[k], shape.ndim + 1), size)
        m.q.in_shapes.append(shape)
        m.q.in_kinds.append(p.in_kinds[k])
    # (lane w1341: no input mapped, every in_axes None, is a program run once whose outputs are repeated to the units, as
    # jax.vmap with axis_size given: the hoist copies every node and `lifted` repeats each output)
    for j in range(len(p.params)):  # small-loop(the program's parameters)
        m.known[values + j] = True
        m.shapes[values + j] = p.param_shapes[j]
        m.at[values + j] = -(j + 1)
    # the outputs' recorded shapes (a value the words of its operation do not give a shape)
    for k in range(len(p.outs)):  # small-loop(the program's outputs)
        if p.outs[k] >= p.n_in:
            var whole = True
            for a in range(p.out_shapes[k].ndim):  # small-loop(a shape's axes)
                whole = whole and p.out_shapes[k].d[a] >= 1
            if whole:
                m.known[p.outs[k]] = True
                m.shapes[p.outs[k]] = p.out_shapes[k]
    # the inputs: a mapped one with its units' axis first (one permute where it stands elsewhere); the basis
    for k in range(p.n_in):  # small-loop(the program's inputs)
        var here = k if (basis < 0 or k < basis) else k - 1
        if k == basis:
            var count = p.in_shapes[k].count()
            if count != size:
                raise Error("ValueError: vmap: the basis of input " + String(k) + " has " + String(count)
                            + " units, not " + String(size))
            if p.in_kinds[k] != PROGRAM_IN_FLOAT:
                raise Error("TypeError: vmap: input " + String(k) + " holds integer ids; a basis is of real numbers")
            # the identity matrix: the running count down a column of ones (1 .. n, a column) equals the running count
            # along a row of ones (1 .. n, a row) on the diagonal alone; 1.0 there and 0.0 elsewhere (a comparison's
            # answer). The counts are whole numbers below 2^24, exact in float32
            var none = List[Int]()
            var column: List[Int] = [count, 1]
            var row: List[Int] = [1, count]
            var unit_word: List[Float32] = [Float32(1.0)]
            var ones_down = program_put(m.q, _FULL, none, column, unit_word)
            var down_operand: List[Int] = [ones_down]
            var down_words: List[Int] = [0, 0, 0]
            var down = m.put(_CUMSUM, down_operand, down_words)
            var ones_along = program_put(m.q, _FULL, none, row, unit_word)
            var along_operand: List[Int] = [ones_along]
            var along_words: List[Int] = [1, 0, 0]
            var along = m.put(_CUMSUM, along_operand, along_words)
            var both: List[Int] = [down, along]
            var equal_word: List[Int] = [0]
            var eye = m.put(OPC_COMPARE, both, equal_word)
            var eye_operand: List[Int] = [eye]
            var laid: List[Int] = [0, count]
            for a in range(p.in_shapes[k].ndim):  # small-loop(a shape's axes)
                laid.append(p.in_shapes[k].d[a])
            var basis_units = m.put(OPC_RESHAPE_N, eye_operand, laid)
            m.at[k] = basis_units
            m.bat[k] = True
            m.sized = True
            continue
        m.at[k] = here
        if in_axes[k] == VMAP_UNMAPPED:
            comptime if not GRAPH_VMAP_HOIST:
                var as_units = m.lifted(k)
                m.at[k] = as_units
                m.bat[k] = True
            continue
        m.bat[k] = True
        var rank = p.in_shapes[k].ndim
        var axis = rn_normalize_axis(in_axes[k], rank + 1)
        if axis != 0:
            var words: List[Int] = [0, axis]
            for a in range(rank + 1):  # small-loop(a shape's axes)
                if a != axis:
                    words.append(a)
            var operand: List[Int] = [here]
            var units_first = m.put(OPC_PERMUTE, operand, words)
            m.at[k] = units_first
    # which calls have one more output read (RULE_C maps a call's first answer alone)
    var more = List[Bool](length=n, fill=False)
    # and which nodes' own values are read, by a node that is no further output of theirs or by the program's outputs
    # (RULE_D takes a call whose every READ answer carries the problems' axis)
    var own_read = List[Bool](length=n, fill=False)
    var calls = False
    for k in range(n):  # driver-loop: over the nodes
        calls = calls or p.code[k] == OPC_FUNCTION
        if p.code[k] == OPC_FUNCTION_OUTPUT and p.a_at[k + 1] > p.a_at[k] and p.args[p.a_at[k]] >= p.n_in:
            more[p.args[p.a_at[k]] - p.n_in] = True
            continue
        if calls:
            for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
                if p.args[j] >= p.n_in:
                    own_read[p.args[j] - p.n_in] = True
    for j in range(len(p.outs)):  # small-loop(the program's outputs)
        if p.outs[j] >= p.n_in:
            own_read[p.outs[j] - p.n_in] = True
    var stamps = List[Int]()
    if calls:
        stamps = call_stamps(p)
    var rules = List[Int](length=n, fill=RULE_UNMAPPED)
    var units = List[Int](length=n, fill=0)
    var exacts = List[Bool](length=n, fill=True)
    for k in range(n):  # driver-loop: over the nodes of the source, in their order
        var value = p.n_in + k
        var places = List[Int]()
        var mapped = False
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
            var place = m.place(p.args[j])
            places.append(place)
            mapped = mapped or m.bat[place]
        if not m.known[value]:
            var found = False
            try:
                var shape = shape_of_node(p, k, m.shapes, m.known, values, found)
                if found:
                    m.shapes[value] = shape
                    m.known[value] = True
            except:
                pass  # (words the session refuses: the run says so in its own words; the shape stays unknown)
        if not mapped:
            # THE HOIST: no operand depends on a mapped input: the recorded node, run once
            var refs = List[Int]()
            for j in range(len(places)):  # small-loop(a node's operands)
                refs.append(m.at[places[j]])
            if len(m.q.code) >= VMAP_MAX_NODES:
                raise Error("ValueError: vmap: the program holds more than " + String(VMAP_MAX_NODES) + " operations")
            var once = program_copy_node(p, k, m.q, refs)
            m.at[value] = once
            continue
        var rule = RULE_UNMAPPED
        var exact = True
        var mapped_value = 0
        try:
            mapped_value = _mapped_node(m, p, k, places, stamps, more, own_read, rules, rule, exact)
        except refusal:
            # (this file's refusals name the node already; any other is a rule's reading of words the session itself
            # refuses: said with the node)
            var text = String(refusal)
            if text.startswith("ValueError: vmap:") or text.startswith("TypeError: vmap:"):
                raise refusal^
            raise _refuse(p, k, "its recorded words are not ones a run takes (" + text + ")")
        m.at[value] = mapped_value
        m.bat[value] = True
        rules[k] = rule
        exacts[k] = exact
        if rule == RULE_E:
            units[k] = size
    # the outputs: each as units, its units' axis where out_axes says
    for k in range(len(p.outs)):  # small-loop(the program's outputs)
        var place = m.place(p.outs[k])
        var shape = p.out_shapes[k]
        for a in range(shape.ndim):  # small-loop(a shape's axes)
            if shape.d[a] < 1:
                raise Error("ValueError: vmap: output " + String(k) + " holds no element; there is nothing to map")
        var made = m.lifted(place)
        var axis = rn_normalize_axis(out_axes[k], shape.ndim + 1)
        if axis != 0:
            var words: List[Int] = [0]
            for a in range(shape.ndim + 1):  # small-loop(a shape's axes)
                if a < axis:
                    words.append(a + 1)
                elif a == axis:
                    words.append(0)
                else:
                    words.append(a)
            var operand: List[Int] = [made]
            made = m.put(OPC_PERMUTE, operand, words)
        m.q.outs.append(made)
        m.q.out_shapes.append(_with_axis(shape, axis, size))
    m.q.out_ids = p.out_ids.copy()
    var repeated = m.repeated
    var sized = m.sized
    return VmapResult(program_prune(m.q), rules^, units^, repeated, sized, exacts^)
