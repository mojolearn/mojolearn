# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CAPTURED OR IMPORTED PROGRAM AS THE OPERATIONS IT HOLDS (lane w1106i, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (f)). A program is a list of session operations over its inputs and its parameters (autograd/program.mojo), and each of
them has the session's own derivative. So a call of one on tensors that require a gradient is also run here, node by node, in
the session that records, and autograd/member_compose.mojo gives the caller the call's own values with that gradient (THE
VALUE, there):

  run, run_torch, profile, run_dynamic    the program's nodes, once
  run_if        the condition's nodes on the inputs without a gradient, then the nodes of the branch its value names
  while_loop    the body's nodes as many times as the call itself went round (its answer `iterations`: the count is a fact of the
                recorded run, and its derivative is the loop's at that count); with iteration=True each round is given its number

NOT HERE, refused in words: decode (each token is fed back as a whole number), a program that writes a state in place, a program
whose workers hold its parameters (DistributedProgram, PartitionedProgram), vjp_if and vjp_while, which are backwards.

THE PARAMETERS are read where they lie, in the program's own session, which the call's record or its node's plan holds as long as
the graph lives; they are constants here (Program.fit trains them). A device session names their words for its executor and
forgets them with the record of the call (`FnRecord.adopted`, as an answer's words).

CARE. Reached by a call that is taken apart alone: a copy of the program's description, and one launch of each node. The loops are
over nodes and rounds. State: none. Unsafe memory operations: the parameters' addresses, as `OpsSession.run_program` reads them."""
from core.cast_in import CastIn, CAST_KIND_SIGNED
from core.fn_entry_kit import fn_lent
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.result_store import result_at
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.cast_ops import upload_cast_i32
from autograd.function_lend import fn_adopt
from autograd.ops_api import OPS_DETACH, OPS_FULL, OPS_RESHAPE_N, OpsSession
from autograd.program import OpsProgram, PROGRAM_IN_IDS, PROGRAM_PARAM_WEIGHT, same_shape
from autograd.program_replay_metadata import PreparedProgramReplay
from autograd.session_parts import _owner_slot, _program_of_handle, _session_ptr
from autograd.session_store import _SlotPtr

#: the classes, and the methods run as their nodes
comptime PROGRAMS_RUN: StaticString = """
Program,ImportedProgram|run,run_torch,profile,run_dynamic,run_if,while_loop
"""


struct _Held(Movable):
    """One program of a call: its description, its nodes' words, and its parameters as leaves of the recording session."""
    var p: OpsProgram
    var replay: PreparedProgramReplay
    var leaves: List[Int]

    def __init__(out self, var p: OpsProgram):
        self.replay = PreparedProgramReplay(p)
        self.p = p^
        self.leaves = List[Int]()


def _opened[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], handle: Int, what: String, ri: Int, mut made: List[Int],
) raises -> _Held:
    """The program behind the state `handle`, for the call that record `ri` holds."""
    var slot: _SlotPtr = _program_of_handle(handle, what)
    var home = _session_ptr[E](_owner_slot(slot))
    var held = _Held(home[].program(slot[].pid))
    for j in range(len(held.p.params)):  # driver-loop: over the program's parameters
        if held.p.param_kind(j) != PROGRAM_PARAM_WEIGHT or home[].is_state(held.p.params[j]):
            raise Error("the program writes a state in place at each run")
        var at = home[]._slot(held.p.params[j])
        var address = home[].owned[at]
        if address == 0 or not same_shape(home[].shapes[at], held.p.param_shapes[j]):
            raise Error("a parameter of the program was freed or changed shape")
        var words = FP(unsafe_from_address=address)
        comptime if E.IS_DEVICE:
            if address not in s[].fnn.records[ri].adopted:
                fn_adopt(s[].ex, words, held.p.param_shapes[j].count())
                s[].fnn.records[ri].adopted.append(address)
                s[].fnn.records[ri].on_device = True
        var h = s[].leaf_nd(words, held.p.param_shapes[j], False, home[].int_words[at])
        made.append(h)
        held.leaves.append(h)
    return held^


def _replayed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], mut held: _Held, inputs: List[Int], mut made: List[Int],
) raises -> List[Int]:
    """The program's nodes on the tensors `inputs`, recorded where the session records; its outputs."""
    if len(inputs) != held.p.n_in:
        raise Error("the program takes " + String(held.p.n_in) + " inputs, got " + String(len(inputs)))
    var values = inputs.copy()
    var operands = List[Int]()
    for k in range(held.p.n_nodes()):  # driver-loop: over the program's nodes
        operands.clear()
        for j in range(held.p.a_at[k], held.p.a_at[k + 1]):  # small-loop(a node's operands)
            var at = held.p.args[j]
            operands.append(held.leaves[-at - 1] if at < 0 else values[at])
        var h = s[]._program_op(k, held.p.code[k], operands, held.replay.nodes[k].ints, held.replay.nodes[k].fs)
        made.append(h)
        values.append(h)
    var outputs = List[Int]()
    for k in range(len(held.p.outs)):  # driver-loop: over the program's outputs
        var at = held.p.outs[k]
        outputs.append(held.leaves[-at - 1] if at < 0 else values[at])
    return outputs^


def _decided[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], mut condition: _Held, inputs: List[Int], mut made: List[Int],
) raises -> Bool:
    """Whether the condition's one value on `inputs` is not 0: run on the inputs as constants, one value read back."""
    var still = List[Int]()
    var none = List[Int]()
    var no_floats = List[Float32]()
    for k in range(len(inputs)):  # small-loop(the program's inputs)
        if s[].int_words[s[]._slot(inputs[k])]:
            still.append(inputs[k])
            continue
        var h = s[].op(OPS_DETACH, [inputs[k]], none, no_floats)
        made.append(h)
        still.append(h)
    var answer = _replayed(s, condition, still, made)
    return s[].scalar(answer[0]) != Float32(0)


def _laid_as_captured[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], p: OpsProgram, k: Int, h: Int, mut made: List[Int],
) raises -> Int:
    """The caller's tensor `h` as input `k`: in the captured extents where it holds as many values (a vector captured as a
    column), else as it is (dynamic shapes)."""
    var slot = s[]._slot(h)
    if s[].int_words[slot] != (p.in_kinds[k] == PROGRAM_IN_IDS):
        raise Error("input " + String(k) + " holds " + ("whole numbers" if s[].int_words[slot] else "floating-point values")
            + ", and the program's input the other kind: the call converts it, and a gradient does not pass through")
    var own = s[].shapes[slot]
    var asked = p.in_shapes[k]
    if same_shape(own, asked) or own.count() != asked.count():
        return h
    var ints: List[Int] = [0]
    for j in range(asked.ndim):  # small-loop(a tensor's axes)
        ints.append(asked.d[j])
    var laid = s[].op(OPS_RESHAPE_N, [h], ints, List[Float32]())
    made.append(laid)
    return laid


def _rounds[E: Exec & Movable & Deinitable](s: Pointer[OpsSession[E], MutUntrackedOrigin], ri: Int) raises -> Int:
    """How many times the loop of record `ri` went round: its answer `iterations`."""
    ref rec = s[].fnn.records[ri]
    for k in range(len(rec.out_names)):  # small-loop(one call's outputs)
        if rec.out_names[k] != "iterations" or rec.outs[k].result == 0:
            continue
        var kept = result_at(rec.outs[k].result)
        ref f = kept[].arrays[rec.outs[k].field]
        var at = Int(f.data.unsafe_ptr())
        if f.on_device() or f.count() != 1:
            break
        if f.dtype == MEMBER_I64:
            for v in fn_lent[DType.int64](at, 1):  # admission: one number, once a call
                return Int(v)
        if f.dtype == MEMBER_I32:
            for v in fn_lent[DType.int32](at, 1):  # admission: as above
                return Int(v)
        if f.dtype == MEMBER_F64:
            for v in fn_lent[DType.float64](at, 1):  # admission: as above
                return Int(v)
    raise Error("the loop did not say how many times it went round")


def _round_number[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], p: OpsProgram, number: Int, mut made: List[Int],
) raises -> Int:
    """The last input of a loop's body given iteration=True: the round's number, in the input's kind and extents."""
    var shape = p.in_shapes[p.n_in - 1]
    if p.in_kinds[p.n_in - 1] == PROGRAM_IN_IDS:
        var one: List[Int32] = [Int32(number)]
        var words = s[].tape.reserve(s[].ex, 1)
        upload_cast_i32(s[].ex, words, CastIn(Int(one.unsafe_ptr()), CAST_KIND_SIGNED, 4, 1, 1, 4, 4), "a loop's round")
        _ = len(one)  # read through its address by the upload
        var h = s[].leaf_nd(words, shape, False, True)
        made.append(h)
        return h
    var dims: List[Int] = [1]
    var value: List[Float32] = [Float32(number)]
    var full = s[].op(OPS_FULL, List[Int](), dims, value)
    made.append(full)
    var ints: List[Int] = [0]
    for j in range(shape.ndim):  # small-loop(a tensor's axes)
        ints.append(shape.d[j])
    var h = s[].op(OPS_RESHAPE_N, [full], ints, List[Float32]())
    made.append(h)
    return h


def _estimator_given[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], pi: Int, key: String
) raises -> Int:
    """The library's state given as argument `key` of plan `pi`'s call: the one the call ran with."""
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        if s[].fnn.plans[pi].keys[k] == key and len(s[].fnn.plans[pi].values[k].handles) == 1:
            return Int(s[].fnn.plans[pi].values[k].handles[0])
    raise Error("'" + key + "' is not a Program")


def _true_given[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], pi: Int, key: String
) -> Bool:
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        if s[].fnn.plans[pi].keys[k] == key:
            return s[].fnn.plans[pi].values[k].number != 0.0
    return False


def programs_run[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], method: String, hs: List[Int], pi: Int, first: Int, mut made: List[Int],
) raises -> List[Int]:
    """The outputs of the program call that plan `pi` ran on the tensors `hs` and answered `first`, as tensors whose gradient
    is the nodes' (module note). A call this module does not state raises the reason."""
    var slot = s[]._slot(first)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    if ri < 0:
        raise Error("its record is gone")
    var state = s[].fnn.records[ri].member.state
    # (everything read of the plan first: the operations below may add plans, and move the list that holds this one)
    var given = List[Int]()
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        ref key = s[].fnn.plans[pi].array_keys[k]
        if key == "@state":
            continue
        var i = s[].fnn.plans[pi].array_inputs[k]
        if (key != "arrays" and key != "tensors") or i < 0 or i >= len(hs):
            raise Error("its inputs are given by name or as numbers: give them in the program's order, as tensors")
        given.append(hs[i])
    var branch = 0
    var decide = 0
    if method == "run_if":
        decide = _estimator_given(s, pi, String("condition"))
        branch = _estimator_given(s, pi, String("otherwise"))
    var numbered = method == "while_loop" and _true_given(s, pi, String("iteration"))
    var body = _opened(s, state, String("the program"), ri, made)
    if len(given) != body.p.n_in - (1 if numbered else 0):
        raise Error("the program takes " + String(body.p.n_in) + " inputs, got " + String(len(given)))
    var inputs = List[Int]()
    for k in range(len(given)):  # driver-loop: over the program's inputs
        inputs.append(_laid_as_captured(s, body.p, k, given[k], made))
    if method == "run_if":
        var condition = _opened(s, decide, String("condition"), ri, made)
        if not _decided(s, condition, inputs, made):
            var other = _opened(s, branch, String("otherwise"), ri, made)
            return _replayed(s, other, inputs, made)
        return _replayed(s, body, inputs, made)
    if method != "while_loop":
        return _replayed(s, body, inputs, made)
    for round in range(_rounds(s, ri)):  # driver-loop: over the loop's rounds, each of which reads the one before
        if numbered:
            inputs.append(_round_number(s, body.p, round, made))
        inputs = _replayed(s, body, inputs, made)
    return inputs^
