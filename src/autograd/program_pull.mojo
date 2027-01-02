# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PULL OF A PROGRAM AS ONE OPERATION OF A PROGRAM (lane w1418, 2027-01-01; Andrew's agenda of that day, slot 5:
"Complete Program.grad and create_graph through library calls"; the design left by lane w1401:
~/mojolearn-evidence/w1401/tasks.txt T1).

WHY AN OPERATION AND NOT NODES OF THE LANGUAGE. Program.grad, .vjp, .jvp, .jacrev, .jacfwd and .hessian write the
derivative of a program as more nodes of the program language (autograd/program_derive.mojo over usermodel/lower.mojo's
reverse pass). That pass needs the shape of every value when the derivative is WRITTEN. A call of the library
(autograd/function_node.mojo OPS_FUNCTION) has no shape in a program's words: its answer's shape is the function's own,
known when the call runs, and its derivative rule is a backward program built when the node is bound to tensors of
those shapes (autograd/ops_api.mojo `_function_bound`). So a program that calls the library is differentiated WHEN IT
RUNS, and its derived program says so with one node:

  OPS_PROGRAM_PULL (127)   operands: the inputs of a program q, in q's order, then a cotangent u of q's one output
                           answer:   J_wrt(q)^T u, in the recorded shape of q's input `wrt`
                           words:    [PULL_FORMAT, key low 32 bits, key high 32 bits, wrt, n_words, q's program words
                                      (autograd/program.mojo `program_words`)..., n_floats]
                           floats:   q's float words
  The key is FNV-1a over every word after the first three and every float's bits, as a custom operation's is
  (autograd/nn_cbw.mojo): a session finds the decoded q of a node by one dictionary read.

q HOLDS NO PARAMETER: the parameters of the program it was made from are inputs of q, behind its own (`pull_lifted`), and
the derived program hands them to the node as operands, so a saved derived program carries them as every program does.

WHAT THE SESSION DOES WITH THE NODE (autograd/ops_api.mojo `_pull_node`): q replayed on the session's own tape, RECORDED,
every call of the library through its derivative rule; then the pull of u through that graph as recorded operations
(`_pull_recorded`), a rule's saved tensors bound to the graph where an operand requires a gradient. In a recording
session the answer is therefore a tensor of the graph that moves with the node's operands and with u: a backward through
the node is a second derivative, by the first-order rules of the operations the recorded pull is made of.

IT IS CLOSED: the derivative of a program that holds a pull is written with a pull of THAT program, so grad of grad, the
pushforward (a pull of a pull, in the cotangent), the second-order form and every map of them are programs of this one
operation and of multiply, sum, add and full. PULL_LEVELS: how deep a pull may stand inside a pull when it runs (the
session's replay of a pull inside a pull is another instance of one function, never the function itself: AGENTS.md
part 6); a fifth derivative through a call is refused in words.

WHAT q MAY HOLD is decided where a derived program is written (autograd/program_derive.mojo `_pull_admit`, which names
the operation it refuses). Here the decoder refuses only what the session's replay inside a pull has no branch for.

THE SAME BITS ON EVERY COLUMN: no kernel of its own; session operations and the rules' own programs.

CARE: a leaf over program words. The words are made once a transform and decoded once a node a session. State: none.
Unsafe memory operations: none."""
from std.memory import bitcast
from autograd.nn_cbw import _fnv, _split_nodes
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT, program_from_words, program_words
from autograd.rankn import RN_MAX_RANK

#: the Session operation code (autograd/ops_api.mojo dispatches it on its no-match path; 127 to 129 were the custom
#: operation's own range, autograd/program.mojo, and no operation took 127)
comptime OPS_PROGRAM_PULL = 127
comptime PULL_FORMAT = 1
#: lane w1439 (lane w1418's task T11): A PULL OF MANY COTANGENTS. The node's first word is PULL_UNITS_BASE + B, B >= 1:
#: the cotangent operand holds B cotangents along a first axis, (B, the output's dims), and the answer is (B, the dims
#: of input `wrt`), row b the pull of cotangent b. The held program is replayed ONCE and pulled B times (autograd/
#: ops_api.mojo `_pull_run`): a Jacobian or a Hessian through a call of the library is one replay and a backward a
#: row, where a pull a row replayed the program once a row. The first word is no part of the key (the key is of the
#: held program and `wrt`): a session decodes the program once for both forms.
comptime PULL_UNITS_BASE = 1048576
#: how deep a pull may stand inside a pull at a run (module note)
comptime PULL_LEVELS = 4
#: where the held program's words begin in a node's integers, and the word that names the input
comptime PULL_WORD_WRT = 3
comptime PULL_WORD_COUNT = 4
comptime PULL_WORDS_AT = 5


def pull_units_of(word: Int) -> Int:
    """What a pull node's first word says: 0, one cotangent (PULL_FORMAT, or the form that answers the value too);
    B >= 1, B cotangents along a first axis (PULL_UNITS_BASE + B); -1, none of them (a damaged record)."""
    if word >= PULL_FORMAT and word <= PULL_UNITS_BASE:
        return 0
    if word > PULL_UNITS_BASE:
        return word - PULL_UNITS_BASE
    return -1


def pull_value_of(word: Int) -> Int:
    """THE PULL THAT ANSWERS ITS VALUE TOO (lane w1439; lane w1418's task T11, first half): a first word of 1 + m with
    1 <= m < PULL_UNITS_BASE says that the node answers ONE LINE: the m words of the held program's output, then the
    words of J_wrt^T u. The replay the pull makes anyway is the value's one forward: a derived form that answers the
    value beside a derivative (Program.vjp) cuts both from the line and runs the program once, where its own nodes ran
    it once more. In a recording session the value's words are the replay's own tensor (the operands are the
    caller's): it moves with them by first-order rules, as the program's own nodes did. This function: m, 0 for every
    other pull."""
    if word > PULL_FORMAT and word <= PULL_UNITS_BASE:
        return word - PULL_FORMAT
    return 0


struct PullOp(Copyable, Movable):
    """One decoded pull: the program, the input the answer is the gradient in, each node's arguments split once, and
    the key and length of the words it was decoded from."""
    var program: OpsProgram
    var wrt: Int
    var p_ints: List[List[Int]]
    var p_fs: List[List[Float32]]
    var key: Int
    var words: Int

    def __init__(out self):
        self.program = OpsProgram()
        self.wrt = 0
        self.p_ints = List[List[Int]]()
        self.p_fs = List[List[Float32]]()
        self.key = 0
        self.words = 0


struct PullState(Movable):
    """A session's decoded pulls and their index by key (as `CbwState` keeps a session's custom operations)."""
    var ops: List[PullOp]
    var by_key: Dict[Int, Int]

    def __init__(out self):
        self.ops = List[PullOp]()
        self.by_key = Dict[Int, Int]()

    def clear(mut self):
        self.ops.clear()
        self.by_key.clear()

    def find(self, ints: List[Int]) raises -> Int:
        """The index of the decoded pull these node words name, or -1."""
        if len(ints) < PULL_WORDS_AT + 2 or pull_units_of(ints[0]) < 0:
            raise Error("ValueError: program_pull: a damaged record of a program's pull")
        var found = self.by_key.find(pull_key_of(ints))
        if found:
            var i = found.value()
            if self.ops[i].words == len(ints) and self.ops[i].wrt == ints[PULL_WORD_WRT]:
                return i
        return -1

    def add(mut self, var op: PullOp) -> Int:
        """Keep a decoded pull; its index."""
        var key = op.key
        self.ops.append(op^)
        self.by_key[key] = len(self.ops) - 1
        return len(self.ops) - 1


def pull_key_of(ints: List[Int]) -> Int:
    """The key node words carry (words 1 and 2)."""
    return (ints[1] & 0xFFFFFFFF) | ((ints[2] & 0xFFFFFFFF) << 32)


def _pull_key(ints: List[Int], fs: List[Float32]) -> Int:
    """The key of node words: FNV-1a over every word after the first three and every float's bits."""
    var h = UInt64(0xCBF29CE484222325)
    for j in range(3, len(ints)):  # driver-loop: over node words, once a transform or a decoding
        h = _fnv(h, bitcast[DType.uint64](Int64(ints[j])))
    for j in range(len(fs)):  # driver-loop: over float words, once a transform or a decoding
        h = _fnv(h, UInt64(bitcast[DType.uint32](fs[j])))
    return Int(bitcast[DType.int64](h))


def pull_lifted(p: OpsProgram) -> OpsProgram:
    """p with its parameters made inputs, behind its own (module note): the same nodes on the same values, every
    reference to parameter j the input n_in + j, every reference to a node moved by the parameters' count. Once a
    transform."""
    var q = OpsProgram()
    var n_in = p.n_in
    var n_p = len(p.params)
    q.live = p.live
    q.n_in = n_in + n_p
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    for j in range(n_p):  # small-loop(the program's parameters)
        q.in_shapes.append(p.param_shapes[j])
        q.in_kinds.append(PROGRAM_IN_FLOAT)
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes, once a transform
        q.code.append(p.code[k])
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
            var rf = p.args[j]
            if rf < 0:
                q.args.append(n_in - rf - 1)
            elif rf >= n_in:
                q.args.append(rf + n_p)
            else:
                q.args.append(rf)
        for j in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(a node's integer words)
            q.ints.append(p.ints[j])
        for j in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(a node's float words)
            q.fs.append(p.fs[j])
        q.end_node()
    q.literals = p.literals.of_floats()  # (the float words keep their index: the nodes are in their order; the parameters are inputs now)
    for j in range(len(p.outs)):  # small-loop(the program's outputs)
        var rf = p.outs[j]
        if rf < 0:
            q.outs.append(n_in - rf - 1)
        elif rf >= n_in:
            q.outs.append(rf + n_p)
        else:
            q.outs.append(rf)
    q.out_shapes = p.out_shapes.copy()
    q.out_ids = p.out_ids.copy()
    return q^


def pull_words(q: OpsProgram, wrt: Int, units: Int = 0, value: Int = 0) -> Tuple[List[Int], List[Float32]]:
    """The integer and float words of the node that pulls q (no parameter: `pull_lifted`) into its input `wrt` (module
    note). `units` (lane w1439) B >= 1: the node takes B cotangents along a first axis (PULL_UNITS_BASE). `value` m >= 1
    (never with `units`): the node answers the output's m words before the gradient's (`pull_value_of`)."""
    var w = program_words(q)
    var words = List[Int](capacity=len(w[0]) + PULL_WORDS_AT + 1)
    var head = PULL_FORMAT
    if units > 0:
        head = PULL_UNITS_BASE + units
    elif value > 0:
        head = PULL_FORMAT + value
    words.append(head)
    words.append(0)
    words.append(0)
    words.append(wrt)
    words.append(len(w[0]))
    for j in range(len(w[0])):  # driver-loop: over the program's description words, once a transform
        words.append(Int(w[0][j]))
    words.append(len(w[1]))
    var floats = List[Float32](capacity=len(w[1]))
    for j in range(len(w[1])):  # driver-loop: over the program's float words, once a transform
        floats.append(w[1][j])
    var key = _pull_key(words, floats)
    words[1] = key & 0xFFFFFFFF
    words[2] = (key >> 32) & 0xFFFFFFFF
    return (words^, floats^)


def pull_from_words(ints: List[Int], fs: List[Float32]) raises -> PullOp:
    """The pull a node's words describe, checked word by word; refused where the words do not give back their key,
    where the input they name takes no gradient, and where the held program holds an operation the session's replay
    inside a pull has no branch for (a scan, a checkpointed segment, a custom operation, a chain)."""
    if len(ints) < PULL_WORDS_AT + 2 or pull_units_of(ints[0]) < 0:
        raise Error("ValueError: program_pull: a damaged record of a program's pull")
    var wrt = ints[PULL_WORD_WRT]
    var n = ints[PULL_WORD_COUNT]
    if n < 1 or PULL_WORDS_AT + n + 1 != len(ints) or ints[PULL_WORDS_AT + n] != len(fs):
        raise Error("ValueError: program_pull: a damaged record of a program's pull (word counts)")
    var xi = List[Int64](capacity=n)
    for j in range(n):  # driver-loop: over the held program's description words, once a node a session
        xi.append(Int64(ints[PULL_WORDS_AT + j]))
    var q = program_from_words(xi, fs, "program_pull: the held program")
    if len(q.params) != 0 or len(q.outs) != 1 or q.outs[0] < 0:
        raise Error("ValueError: program_pull: the held program answers one output and reads no parameter (its "
                    + "parameters are its last inputs)")
    if wrt < 0 or wrt >= q.n_in or q.in_kinds[wrt] != PROGRAM_IN_FLOAT:
        raise Error("ValueError: program_pull: the pull is into input " + String(wrt) + ", which is no float input of "
                    + "the held program")
    if len(q.out_ids) > 0 and q.out_ids[0] != 0:
        raise Error("TypeError: program_pull: the held program answers integer words, which have no derivative")
    for k in range(q.n_nodes()):  # driver-loop: over the held program's nodes, once a node a session
        var code = q.code[k]
        if code == 118 or code == 119 or code == 120 or code == 126 or code == 315:
            raise Error("ValueError: program_pull: the held program holds a scan, a checkpointed segment, a custom "
                        + "operation or a chain (node " + String(k) + "), which a program differentiated through a "
                        + "call of the library does not hold: take that gradient when the program runs (Program.vjp_if)")
    if _pull_key(ints, fs) != pull_key_of(ints):
        raise Error("ValueError: program_pull: a damaged record of a program's pull (its key does not match its words)")
    var op = PullOp()
    _split_nodes(q, op.p_ints, op.p_fs)
    op.program = q^
    op.wrt = wrt
    op.key = pull_key_of(ints)
    op.words = len(ints)
    return op^


def pull_answer_dims(words: List[Int], first: Int, stop: Int) -> List[Int]:
    """The recorded dims of the answer of the pull whose node words are words[first : stop]: those of the held
    program's input `wrt`, read from the words' head alone (no decoding). [-1] where the words do not say (a damaged
    record, or a tensor without an axis, which answers an empty list). Once a node of a transform."""
    var unknown: List[Int] = [-1]
    if stop - first < PULL_WORDS_AT + 3:
        return unknown^
    var units = pull_units_of(words[first])  # (lane w1439: B cotangents answer (B, the input's dims))
    if units < 0:
        return unknown^
    var wrt = words[first + PULL_WORD_WRT]
    # the held program's words: [version, n_in, (ndim, dims...) an input, ...]
    var n_in = words[first + PULL_WORDS_AT + 1]
    if wrt < 0 or wrt >= n_in:
        return unknown^
    var at = first + PULL_WORDS_AT + 2
    for k in range(wrt + 1):  # small-loop(the held program's inputs up to the one asked)
        if at >= stop:
            return unknown^
        var nd = words[at]
        if nd < 0 or nd > RN_MAX_RANK or at + nd >= stop:
            return unknown^
        if k == wrt:
            var dims = List[Int](capacity=nd + 1)
            if units > 0:
                if nd + 1 > RN_MAX_RANK:
                    return unknown^
                dims.append(units)
            var count = 1
            for a in range(nd):  # small-loop(a shape's axes)
                if words[at + 1 + a] < 1:
                    return unknown^
                dims.append(words[at + 1 + a])
                count *= words[at + 1 + a]
            var valued = pull_value_of(words[first])
            if valued > 0:
                # (the form that answers the value too: one line, the output's words and then the gradient's)
                var line: List[Int] = [valued + count]
                return line^
            return dims^
        at += 1 + nd
    return unknown^
