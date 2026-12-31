# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Explicit data-dependent control flow over captured graphs. Every branch,
# predicate read, loop iteration and state copy is driven by compiled Mojo.
# No graph format change: component Programs still save/load independently.
# The Python entry point is program_control_pyapi.mojo.
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY, OP_FILL
from autograd.program_loop import (
    LOOP_DONE, LOOP_ITER, LOOP_STOPPED, LOOP_BAD, LOOP_WORDS, LOOP_MAX_EXACT, EXECUTOR_TIMERS, LOOP_CHECK_AUTO,
    OP_LOOP_TICK, OP_LOOP_COMMIT, OP_LOOP_ADVANCE, OP_LOOP_APPEND, OP_LOOP_ITER_WORD, OP_LOOP_SHADOW, LoopTimers,
    loop_check_every, loop_auto_chunk,
)
from autograd.ops_api import OpsSession, ops_session
from autograd.program import OpsProgram, PROGRAM_IN_IDS
from autograd.op_declared import OPR_INTS, op_result_ints  # lane w1131
from autograd.program_kept import program_optimized
from autograd.program_optimize import program_optimize, value_source
from autograd.program_runtime import parameter_buffers, replay_values_prepared
# lane w1223: THE CONSTANTS OF ONE LOOP'S CALL (autograd/program_fold.mojo, the second half of its note). Lane w1233:
# run once in the loop's own storage and read from there (`LoopConstants`): no copy, no buffer of the call, and no
# second instance of the training replay
from autograd.program_optimize import fold_nodes, _written_values, fold_constants_program, fold_rest_program
from autograd.program_fold import GRAPH_CONSTANT_FOLD, FOLD_KEPT
from autograd.control_replay_metadata import ControlReplay
from autograd.cast_ops import upload_cast, upload_cast_i32
from autograd.rankn import ShapeN
from autograd.tape import Tape
from autograd.program_io import ProgramInput, HostArray


def _signature(base: OpsProgram, other: OpsProgram) raises:
    if other.n_in != base.n_in:
        raise Error("control-flow programs must have the same input count")
    for k in range(base.n_in):  # driver-loop: over input metadata
        if other.in_kinds[k] != base.in_kinds[k] or other.in_shapes[k].ndim != base.in_shapes[k].ndim:
            raise Error("control-flow programs must have the same input ranks and kinds")


# Lane w1130 (2026-12-30): THE STORAGE A CONTROL OPERATION NEEDS IS THE SESSION'S, KEPT FROM CALL TO CALL. The state, the
# register block, the token record, the shadows and the staging buffers take the first slots of the scratch tape the
# components run on, in one fixed order, and `_execute`'s reset steps back to the slot after them, never to the first: a
# component's values take the slots above, as they do in every run. Before, each of them was an executor buffer allocated
# (and filled with zeros by a launch) and freed at every `run_if`, `while_loop` and `decode`. A repeat call of the same
# shapes allocates nothing. What still allocates: a state whose shape a body CHANGES (it leaves the kept slot for a buffer
# of the call's own, freed at its end), and a staging buffer no declaration announced.
#
# A body's own values are not placed (autograd/program_optimize.mojo `program_placement`): a loop would pay the
# placement's walk at every iteration for storage it keeps in any case.


def _execute[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, mut replay: ControlReplay,
    buffers: List[FP], shapes: List[ShapeN], mut temps: List[Int], kept: Int,
) raises -> List[Int]:
    """Component `p` on the scratch tape, above its first `kept` slots (the operation's own storage)."""
    s._drop_temps(temps)
    temps.clear()
    s.tape.reset()
    s.tape._cursor = kept
    var params = parameter_buffers(s, p)
    if not replay.ready:
        replay.no_grad = List[Bool](length=len(params), fill=False)
        replay.prepare(p)
    replay.parameters.clear()
    return replay_values_prepared(s, p, replay.graph, buffers, shapes, params,
                                  replay.no_grad, temps, replay.parameters)


struct LoopConstants(Movable):
    """THE CONSTANTS OF ONE COMPONENT OF A LOOP, FOR ONE CALL (lane w1223 found them, `_loop_fold`; lane w1233 made them
    cost nothing). The component is cut in two (autograd/program_optimize.mojo `fold_constants_program`,
    `fold_rest_program`): `consts`, its constant nodes, with the kept ones for outputs; `rest`, the nodes that run at
    every iteration, with each kept constant as one more input.

    HOW THEY ARE KEPT, AND WHY IT COSTS NO CALLER ANYTHING. At the component's first run of the call `consts` runs
    once, in the first slots above the loop's own storage (`_execute_constants`), and the mark every later run of
    either component is reset to moves above those slots: the constants' words then lie in storage the session keeps
    from call to call, as the loop's state and register block do, and nothing takes those slots again before the
    call ends. So the first iteration makes exactly the launches the captured component made (the constants first:
    they read parameters alone, so their words are the same wherever they stand; the nodes that run keep their order),
    every later iteration makes the constants' launches fewer, and NOTHING IS ADDED: no buffer of the call, no fill, no
    copy, nothing to free; a repeat call of the same shapes allocates nothing (identity.w1130.loop-allocates-nothing
    still holds for a loop with a constant). A loop whose body runs once, or never, pays nothing for the fold but
    `_loop_fold`'s walk. THE FORM LANE w1223 WROTE copied each kept constant into a buffer the call allocated (zero
    filled by a launch), copied by a second launch and freed at the call's end: a loop of one or two iterations made
    MORE launches than as captured, and every call allocated; that form is gone, with its second instance of the
    training replay here.

    NOTHING SURVIVES THE CALL: the next call's reset takes the scratch tape from its first slot, and `consts` runs
    again from the parameters as they then are."""
    #: how many constants a node that runs every iteration (or the caller) reads; 0: nothing is folded
    var kept: Int
    var consts: OpsProgram
    var rest: OpsProgram
    #: by node of `consts` and of `rest`: the component's own node (what a refusal names)
    var const_sources: List[Int]
    var rest_sources: List[Int]
    #: the kept constants' words and shapes, in the order `rest` takes them as inputs; filled by the one run
    var words: List[FP]
    var shapes: List[ShapeN]
    var made: Bool

    def __init__(out self):
        self.kept = 0
        self.consts = OpsProgram()
        self.rest = OpsProgram()
        self.const_sources = List[Int]()
        self.rest_sources = List[Int]()
        self.words = List[FP]()
        self.shapes = List[ShapeN]()
        self.made = False

    def __init__(
        out self, kept: Int, var consts: OpsProgram, var rest: OpsProgram, var const_sources: List[Int],
        var rest_sources: List[Int],
    ):
        self.kept = kept
        self.consts = consts^
        self.rest = rest^
        self.const_sources = const_sources^
        self.rest_sources = rest_sources^
        self.words = List[FP]()
        self.shapes = List[ShapeN]()
        self.made = False


def _execute_constants[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], mut found: LoopConstants, mut temps: List[Int], above: Int,
) raises -> Int:
    """The constants of a loop's component, run ONCE a call, in the slots from `above` (`LoopConstants`). Answers the
    slot after them: the mark every later run of either component starts from, so that their words stay for the call.
    Reached only where `found.kept > 0`, at the component's first run."""
    var replay = ControlReplay()
    replay.no_grad = List[Bool](length=len(found.consts.params), fill=False)
    replay.prepare(found.consts)
    replay.graph.name_sources(found.const_sources)
    var no_inputs = List[FP]()
    var no_shapes = List[ShapeN]()
    var answers = _execute(s, found.consts, replay, no_inputs, no_shapes, temps, above)
    for k in range(len(answers)):  # driver-loop: over the kept constants, once a loop's call
        var slot = s._slot(answers[k])
        var shape = s.shapes[slot]
        found.words.append(s.tape.value_of(s.ex, s.tensors[slot]))
        found.shapes.append(shape)
    found.made = True
    return s.tape._cursor


def _execute_rest[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], mut found: LoopConstants, mut replay: ControlReplay,
    mut buffers: List[FP], mut shapes: List[ShapeN], mut temps: List[Int], above: Int,
) raises -> List[Int]:
    """`_execute` for a loop's component that holds constants of the call (`LoopConstants`): the nodes that run at every
    iteration, each kept constant's words one more input (appended to `buffers` and `shapes` for this run and taken
    off again: the two lists are the iteration's, and the other component reads them). Reached only where
    `found.kept > 0`, after `_execute_constants`."""
    if not replay.ready:
        replay.no_grad = List[Bool](length=len(found.rest.params), fill=False)
        replay.prepare(found.rest)
        replay.graph.name_sources(found.rest_sources)
    var count = len(found.words)
    for q in range(count):  # small-loop(a component's kept constants)
        buffers.append(found.words[q])
        shapes.append(found.shapes[q])
    var answers = _execute(s, found.rest, replay, buffers, shapes, temps, above)
    for q in range(count):  # small-loop(a component's kept constants)
        _ = buffers.pop()
        _ = shapes.pop()
    return answers^


def _loop_fold(p: OpsProgram, other: OpsProgram) -> LoopConstants:
    """THE CONSTANTS OF ONE LOOP'S CALL, for the loop's component `p` (its body, or its condition), `other` being the
    component that runs between two runs of `p` (lane w1223; autograd/program_fold.mojo, THE FOLD ACROSS RUNS).

    A while_loop is ONE native call that holds its session from its first iteration to its last, as a fit is. Inside it
    the statements that write a session buffer are (autograd/program_control.mojo `control_run`, read whole):
      the two components' own operations                  a parameter one of them may write in place is excluded:
                                                          `p`'s by `fold_nodes` (`StepRecord.written`), `other`'s here
                                                          (it is handed to `fold_nodes` as a parameter that changes)
      OP_LOOP_COMMIT / OP_LOOP_APPEND / OP_LOOP_TICK /    they write the carried state (the components' INPUTS, never a
      OP_LOOP_ADVANCE / OP_LOOP_ITER_WORD                 constant's operand), the record and the register block
      OP_LOOP_SHADOW and the append caches' restore       declared STATE written in place by the body: no weight
                                                          (`fold_nodes` folds through weights alone)
    and nothing else can run on the session before the call returns. So a node all of whose operands are weights that
    neither component writes (or such nodes) makes the same words at every iteration: it is run at the first and its
    words are kept for the call (`LoopConstants`: where, and why that adds no launch and no storage). NOTHING SURVIVES
    THE CALL, so no writer between two calls can make a kept word stale. Once a loop's call: the walks of
    `fold_nodes` over the component's words, and, where it holds a constant, the two programs made of it. A
    component without such a node answers nothing and runs as it did.

    A CONSTANT THAT IS AN OUTPUT of the component is kept like any other (lane w1233; lane w1223 left such a component
    unfolded for fear that the commit took an output's buffer: `_commit_state` never does: it copies an output's words
    into the state's buffer, behind the gate, and a resized state gets a buffer of the call's own)."""
    var count = len(p.params)
    if count == 0 or p.n_nodes() == 0:
        return LoopConstants()
    var varying = List[Bool](length=count, fill=False)
    if other.n_nodes() > 0 and len(other.params) > 0:
        var written = _written_values(other)
        for j in range(count):  # driver-loop: over the component's parameters, once a loop's call
            for q in range(len(other.params)):  # driver-loop: over the other component's parameters
                if other.params[q] == p.params[j] and written[other.n_values() + q]:
                    varying[j] = True
    var kinds = fold_nodes(p, varying, -1)
    var keeps = 0
    for k in range(len(kinds)):  # driver-loop: over the component's nodes, once a loop's call
        if kinds[k] == FOLD_KEPT:
            keeps += 1
    if keeps == 0:
        return LoopConstants()
    var const_sources = List[Int]()
    var consts = fold_constants_program(p, kinds, const_sources)
    var rest_sources = List[Int]()
    var rest = fold_rest_program(p, kinds, rest_sources)
    return LoopConstants(keeps, consts^, rest^, const_sources^, rest_sources^)


def _predicate[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, mut replay: ControlReplay,
    buffers: List[FP], shapes: List[ShapeN], mut temps: List[Int], kept: Int,
) raises -> Bool:
    var outputs = _execute(s, p, replay, buffers, shapes, temps, kept)
    if len(outputs) != 1 or s.shapes[s._slot(outputs[0])].count() != 1:
        raise Error("control-flow condition must return one scalar")
    var value = s.scalar(outputs[0])
    if (bitcast[DType.uint32](value) & UInt32(0x7FFFFFFF)) >= UInt32(0x7F800000):
        raise Error("control-flow condition must be finite")
    return value != 0


def _shadow_mask[E: Exec & Movable & Deinitable](mut s: OpsSession[E], body: OpsProgram) raises -> List[Bool]:
    """Which body parameters the loop's gate shadows (lane x1b): declared
    state, except (lane x45c) append-only state, a full-causal KV cache
    whose position word is a shadowed parameter of the same body. The gate
    restores the word after a body run past the stop; the cache itself is
    taken back to that word once, when the loop leaves
    (`OpsSession.steps_append_restore`, lane fx-kv-inplace: the device's
    linear cache is repacked at the new stride by every append, so such a
    body moves the committed slots as well as writing past the word; the
    host cache, at a fixed stride, is written only past the word). The
    cache is neither copied per iteration nor counted against
    LOOP_DRAIN_FLOATS, so a decode body over many layers keeps its
    chunk."""
    var params = parameter_buffers(s, body)
    var n = len(body.params)
    var mask = List[Bool](length=n, fill=False)
    for j in range(n):  # driver-loop: over body parameters (declared state)
        mask[j] = s.is_state(body.params[j])
    for j in range(n):  # driver-loop: over body parameters (append-only state)
        if not mask[j]:
            continue
        var q = s.append_words_of(Int(params[j]))
        if q == 0:
            continue
        for k in range(n):  # driver-loop: over body parameters (the position word of an append-only cache)
            if k != j and mask[k] and Int(params[k]) == q and s.append_words_of(Int(params[k])) == 0:
                mask[j] = False
    return mask^


# TOMBSTONE: _copy_state (REFACTORED: per-iteration copy of the carried state into fresh buffers plus a drain) deleted 2026-11-08 by lane/fix-d3-executor-loops; code recoverable at 22ac89b54c.
# The bounded loop now carries its state in place (`_commit_state`, OP_LOOP_COMMIT) and stops on the device (OP_LOOP_TICK).
# Restore: git apply experiments/removed/EXECUTOR_LOOP_DRIVER_LOOPS.patch; record in docs/TOMBSTONES.md.


def _lap[E: Exec & Movable & Deinitable](mut s: OpsSession[E], mut timers: LoopTimers, name: String) raises:
    """Per-op timer mark (`MOJOLEARN_EXECUTOR_TIMERS`): drain the executor and
    charge the time since the last mark to `name`. Compiled out when off."""
    comptime if EXECUTOR_TIMERS:
        s.ex.sync()
        timers.lap(name)


def _land[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], dsts: List[FP], srcs: List[FP], counts: List[Int],
) raises:
    """`counts[k]` words of the executor buffer `srcs[k]` into the host memory `dsts[k]`, for every k, with ONE wait
    (lane w1122: each copy queued behind the work that writes its buffer, `Exec.download_async`, then one `sync`; a
    host executor copies at once and waits for nothing). A failure drains the queue before it is raised, so no queued
    copy writes a `dst` after its owner is gone. Once per loop run."""
    try:
        for k in range(len(dsts)):  # driver-loop: over the loop's final state tensors (one queued copy each)
            if counts[k] > 0:
                s.ex.download_async(dsts[k], srcs[k], counts[k])
        s.ex.sync()
    except error:
        try:
            s.ex.sync()
        except:
            pass  # the failure below is the one the caller sees
        raise error^


def _free_owned[E: Exec & Movable & Deinitable](mut s: OpsSession[E], buffers: List[FP], owned: List[Bool]):
    """Return the buffers the call itself allocated (`owned`): a state a body resized, a staging buffer nothing
    announced. The others are the scratch tape's. Quiet: this runs on the error path too."""
    for k in range(len(owned)):  # driver-loop: over loop-carried state tensors
        if owned[k]:
            try:
                s.ex.free(buffers[k])
            except:
                pass


def _overlaps(addr: Int, n: Int, base: Int, m: Int) -> Bool:
    """[addr, addr + n) and [base, base + m) (float32 words) share a word."""
    return addr < base + 4 * m and base < addr + 4 * n


def _commit_state[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], body: OpsProgram, outputs: List[Int], words: FP,
    mut buffers: List[FP], mut owned: List[Bool], mut shapes: List[ShapeN],
    mut scratch: List[FP], mut scratch_owned: List[Bool], mut scratch_n: List[Int],
    gated_only: Bool,
) raises:
    """Write the body's outputs into the carried state buffers in place, each
    behind the register block's gate (OP_LOOP_COMMIT, a bit copy). An output
    that reads another state buffer is staged first, so no commit overwrites
    a value a later commit still reads. With `gated_only` (several iterations
    between flag reads) every output must keep its state tensor's shape;
    otherwise (the gate is known open) a resized output takes a new buffer."""
    var n_state = len(outputs)
    var srcs = List[FP]()
    var out_shapes = List[ShapeN]()
    for k in range(n_state):  # driver-loop: over loop-carried state tensors
        var slot = s._slot(outputs[k])
        var sh = s.shapes[slot]
        # lane x1: int32-word state (token ids, positions) is carried like
        # float state; each output keeps its state input's kind.
        if s.int_words[slot] != (body.in_kinds[k] == PROGRAM_IN_IDS):
            raise Error("ValueError: while_loop state output " + String(k) + " must hold the kind of its state input"
                        + " (integer ids for an ids input, floating-point values otherwise)")
        if sh.ndim != body.in_shapes[k].ndim:
            raise Error("while_loop body must preserve each state tensor's rank")
        if gated_only and not sh.same(shapes[k]):
            raise Error("ValueError: while_loop with check_every above 1 needs a body that keeps each state tensor's shape")
        srcs.append(s.tape.value_of(s.ex, s.tensors[slot]))
        out_shapes.append(sh)
    # Stage the outputs that read a state buffer other than their own (or a
    # shifted view of their own): every staging copy is enqueued before the
    # first commit.
    for k in range(n_state):  # driver-loop: over loop-carried state tensors
        var addr = Int(srcs[k])
        var n = out_shapes[k].count()
        var staged = False
        for j in range(n_state):  # driver-loop: over loop-carried state tensors (alias test, addresses only)
            if j == k and addr == Int(buffers[k]):
                continue
            if _overlaps(addr, n, Int(buffers[j]), shapes[j].count()):
                staged = True
        if staged:
            # One staging buffer per state slot (`scratch_n[k]` words; 0 =
            # none yet): the kept one `control_run` reserved where the body
            # says this output reads another state, else one of the call's
            # own, made at its first use and kept for the loop.
            if scratch_n[k] < n:
                if scratch_owned[k]:
                    s.ex.free(scratch[k])
                    scratch_owned[k] = False
                scratch[k] = s.ex.alloc(n)
                scratch_owned[k] = True
                scratch_n[k] = n
            var a = Args()
            a.p0 = srcs[k]
            a.p1 = scratch[k]
            s.ex.launch[OP_COPY](a, n)
            srcs[k] = scratch[k]
    for k in range(n_state):  # driver-loop: over loop-carried state tensors
        if Int(srcs[k]) == Int(buffers[k]):
            if not gated_only:
                shapes[k] = out_shapes[k]
            continue
        var n = out_shapes[k].count()
        if n != shapes[k].count():
            # Only reached with the gate known open (gated_only is False).
            var fresh = s.ex.alloc(n)
            var c = Args()
            c.p0 = srcs[k]
            c.p1 = fresh
            s.ex.launch[OP_COPY](c, n)
            if owned[k]:
                s.ex.free(buffers[k])
            buffers[k] = fresh
            owned[k] = True
            shapes[k] = out_shapes[k]
            continue
        var a = Args()
        a.p0 = srcs[k]
        a.p1 = buffers[k]
        a.p2 = words
        s.ex.launch[OP_LOOP_COMMIT](a, n)
        if not gated_only:
            shapes[k] = out_shapes[k]


# ---------------------------------------------------------------- entries
# The typed entries behind program_control_pyapi.mojo: control_prepare
# checks and optimizes the component programs, the door converts the input
# arrays against the prepared body, and control_run uploads, drives the
# branch or the bounded loop and downloads the results to the host.
struct ControlPlan(Movable):
    var body: OpsProgram
    var condition: OpsProgram
    var other: OpsProgram
    var is_loop: Bool
    var maximum: Int
    #: iterations between two host reads of the loop's register block
    var check_every: Int
    #: the body and the condition take the iteration register as a last input
    var iteration_input: Bool
    #: lane x1: False for a loop with no condition program (it runs to the
    #: bound: a decode of a fixed token count)
    var has_condition: Bool
    #: lane x1: record state 0 after every committed iteration (the tokens
    #: of a decode loop), returned as ControlResult.history
    var history: Bool
    #: lane x1b: `check_every` came from the chunk rule (check_every 0): the
    #: first iteration is read first, and the loop keeps `check_every` only
    #: when that iteration kept every state tensor's shape (1 otherwise)
    var auto_chunk: Bool
    #: lane x1b: iterations can run past the stop (a condition and a chunk
    #: above 1) and the body writes declared state in place: the loop
    #: shadows that state behind the gate (OP_LOOP_SHADOW)
    var shadow: Bool

    def __init__(out self, var body: OpsProgram, var condition: OpsProgram, var other: OpsProgram,
                 is_loop: Bool, maximum: Int, check_every: Int = 1, iteration_input: Bool = False,
                 has_condition: Bool = True, history: Bool = False, auto_chunk: Bool = False,
                 shadow: Bool = False):
        self.body = body^
        self.condition = condition^
        self.other = other^
        self.is_loop = is_loop
        self.maximum = maximum
        self.check_every = check_every
        self.iteration_input = iteration_input
        self.has_condition = has_condition
        self.history = history
        self.auto_chunk = auto_chunk
        self.shadow = shadow


struct ControlResult(Movable):
    var outputs: List[HostArray]
    var iterations: Int
    var stopped: Bool
    #: ControlPlan.history: (iterations, state 0's element count), one row a
    #: committed iteration; empty otherwise
    var history: List[HostArray]

    def __init__(out self):
        self.outputs = List[HostArray]()
        self.iterations = 0
        self.stopped = False
        self.history = List[HostArray]()


def control_prepare[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, body_id: Int, condition_id: Int, other_id: Int, condition_sid: Int, other_sid: Int,
    maximum: Int, optimize: Bool, check_every: Int = 1, iteration_input: Bool = False, history: Bool = False,
) raises -> ControlPlan:
    # other_id >= 1 selects if/else; other_id == 0 selects a bounded while.
    # condition_id == 0 (a loop only, lane x1): no condition, the loop runs
    # to max_iterations (Program.decode).
    if condition_sid != sid or other_sid != sid:
        raise Error("control-flow programs must belong to the same session")
    var s = ops_session[E, KIND](sid)
    if s[].tape.is_recording():
        raise Error("control flow requires an inference session")
    var body = s[].program(body_id)
    var is_loop = other_id == 0
    var has_condition = condition_id != 0
    if not has_condition and not is_loop:
        raise Error("ValueError: run_if needs a condition program")
    if history and not is_loop:
        raise Error("ValueError: a token record needs a loop")
    var condition = s[].program(condition_id) if has_condition else body.copy()
    var other = body.copy() if is_loop else s[].program(other_id)
    return control_prepare_of(s, body^, condition^, other^, is_loop, has_condition, maximum, optimize, check_every,
                              iteration_input, history, body_id, condition_id, other_id)


def _component_optimized[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], component: OpsProgram, pid: Int,
) raises -> OpsProgram:
    """`component` as the graph passes leave it: program `pid`'s kept plan, or (0) the passes run for this call."""
    if pid > 0:
        return program_optimized(s, pid)
    var plan = program_optimize(component)
    return plan.program.copy()


def control_prepare_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], var body: OpsProgram, var condition: OpsProgram, var other: OpsProgram,
    is_loop: Bool, has_condition: Bool, maximum: Int, optimize: Bool, check_every: Int = 1, iteration_input: Bool = False,
    history: Bool = False, body_id: Int = 0, condition_id: Int = 0, other_id: Int = 0,
) raises -> ControlPlan:
    """`control_prepare` of the programs themselves (their parameters tensors of session `s`): lane w1106i, whose components
    may have been brought into it from another session for one call (autograd/session_program_member.mojo `_component`).
    An id says that the component IS that program of `s`, so that `optimize` takes the plan it keeps; 0: it is not."""
    if s[].tape.is_recording():
        raise Error("control flow requires an inference session")
    if not is_loop:
        _signature(body, other)
    elif maximum < 0:
        raise Error("while_loop max_iterations must be nonnegative")
    if has_condition:
        _signature(body, condition)
        if len(condition.outs) != 1:
            raise Error("control-flow condition must return one scalar")
    var every = 1
    if is_loop:
        every = loop_check_every(check_every, "while_loop")
        # TOMBSTONE: the forced per-iteration status read of a body with a block step op (REFACTORED: in-place state is shadowed behind the gate, OP_LOOP_SHADOW) deleted 2026-11-08 by lane/x1b-executor-gated-state-chunked-loop; code recoverable at f59d913b0b.
        # Restore: git apply experiments/removed/EXECUTOR_GATED_STATE_CHUNKED_LOOP.patch; record in docs/TOMBSTONES.md.
        if maximum > LOOP_MAX_EXACT:
            raise Error("ValueError: while_loop max_iterations must be at most " + String(LOOP_MAX_EXACT)
                        + ", got " + String(maximum))
        var n_state = body.n_in - (1 if iteration_input else 0)
        if iteration_input:
            # The register is one value: a float (exact below 2**24) or, for
            # an ids input (lane x1), an int32 word `take`/`index` can read.
            if body.n_in < 1 or body.in_shapes[n_state].count() != 1:
                raise Error("ValueError: while_loop with iteration=True needs a last body input of one value")
        if len(body.outs) != n_state:
            raise Error("while_loop body must return one tensor per input")
        if history and n_state < 1:
            raise Error("ValueError: a token record needs at least one state input")
        # lane x1: int32-word state is carried as it is; each output must
        # keep its input's kind (an int32 argmax cannot become float state,
        # nor a float value ids state). The rest is checked at each commit.
        for k in range(len(body.outs)):  # driver-loop: over int32-word argmax outputs and their state kinds
            var value_ref = body.outs[k]
            if value_ref >= body.n_in:
                var node = value_ref - body.n_in
                var at = body.i_at[node]
                var picked = body.ints[at + 2] if body.i_at[node + 1] - at > 2 else 0
                if op_result_ints(body.code[node], picked) == OPR_INTS and body.in_kinds[k] != PROGRAM_IN_IDS:
                    raise Error("ValueError: while_loop state output " + String(k)
                                + " holds integer ids; its state input must be ids")
    if optimize:
        # lane w1130: the plan a program keeps for its life (autograd/program_kept.mojo), where the component is a program
        # of this session (its id given); one brought from another session for the call has its passes run here. A
        # component the operation never runs (a loop's other branch, no condition) is left as it is.
        body = _component_optimized(s[], body, body_id)
        if has_condition:
            condition = _component_optimized(s[], condition, condition_id)
        if not is_loop:
            other = _component_optimized(s[], other, other_id)
    var auto_chunk = False
    var shadow = False
    if is_loop:
        # lane x1b: the declared state the body writes in place (a block step
        # op's state, kv and words are its parameters; state is a property of
        # the buffer, OpsSession.buffer_kind).
        var shadow_floats = 0
        var shadowed = _shadow_mask(s[], body)
        for j in range(len(body.params)):  # driver-loop: over body parameters, for declared state written in place
            if shadowed[j]:
                shadow_floats += body.param_shapes[j].count()
        if every == LOOP_CHECK_AUTO:
            auto_chunk = True
            every = loop_auto_chunk(maximum, has_condition, shadow_floats)
        # Bodies past the stop exist only when a condition can stop the loop
        # between two reads; with none every enqueued body commits.
        shadow = has_condition and every > 1 and shadow_floats > 0
    return ControlPlan(body^, condition^, other^, is_loop, maximum, every, iteration_input, has_condition, history,
                       auto_chunk, shadow)


def control_run[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, plan: ControlPlan, var inputs: List[ProgramInput],
) raises -> ControlResult:
    var s = ops_session[E, KIND](sid)
    var body = plan.body.copy()
    var condition = plan.condition.copy()
    var other = plan.other.copy()
    var is_loop = plan.is_loop
    var maximum = plan.maximum
    var buffers = List[FP]()
    #: per state: the buffer is the call's own (a body resized it), not the scratch tape's
    var owned = List[Bool]()
    var shapes = List[ShapeN]()
    s[]._code_check()  # lane w1130a: the losses of the session's own graph are searched on its own tape, which steps aside here
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    try:
        s[].tape.no_grad()
        s[].tape.reset()
        for k in range(len(inputs)):  # driver-loop: over initial state upload
            var sh = inputs[k].shape
            var buf = s[].tape.reserve(s[].ex, max(sh.count(), 1))  # (every word is written by its upload or cast)
            buffers.append(buf)
            owned.append(False)
            shapes.append(sh)
            if body.in_kinds[k] == PROGRAM_IN_IDS:
                upload_cast_i32(s[].ex, buf, inputs[k].src, "control-flow ids")
            else:
                upload_cast(s[].ex, buf, inputs[k].src)
    except err:
        swap(held, s[].tape)
        swap(held, s[].prog_tape)
        raise err
    _ = inputs^  # retain scalar sequence owners until all input uploads finish
    var temps = List[Int]()
    # Owners are local to this admitted control operation. Preparation remains
    # lazy until a component executes; only its native node metadata is reused.
    var body_replay = ControlReplay()
    var condition_replay = ControlReplay()
    var other_replay = ControlReplay()
    var result = ControlResult()
    var iterations = 0
    var stopped = False
    # The loop's staging slots.
    var scratch = List[FP]()
    var scratch_owned = List[Bool]()
    var scratch_n = List[Int]()
    # lane x1b: the declared state the body writes in place, its shadows
    # and their float counts.
    var shadow_live = List[FP]()
    var shadow_copy = List[FP]()
    var shadow_n = List[Int]()
    # lane fx-kv-inplace: the append-only state the gate does not shadow
    # (`_shadow_mask`) and its position words, as buffer addresses.
    var append_live = List[Int]()
    var append_words = List[Int]()
    # lane w1223: THE CONSTANTS OF THIS LOOP'S CALL (`_loop_fold`): each component's (lane w1233: `LoopConstants`, kept
    # in the loop's own storage: nothing to free). Empty for a conditional, and for a loop without a constant
    var body_fold = LoopConstants()
    var condition_fold = LoopConstants()
    try:
        if is_loop:
            comptime if GRAPH_CONSTANT_FOLD:
                body_fold = _loop_fold(body, condition)
                if plan.has_condition:
                    condition_fold = _loop_fold(condition, body)
            # Lane fix-d3-executor-loops (2026-11-08): the executor's bounded
            # loop (autograd/program_loop.mojo). The carried state stays in
            # the uploaded buffers and is updated in place (OP_LOOP_COMMIT);
            # the condition goes to the register block on the device
            # (OP_LOOP_TICK) and the iteration register counts committed
            # iterations (OP_LOOP_ADVANCE). The host reads the block once
            # every `check_every` iterations, after a tick and before its
            # body, so with check_every = 1 no body runs after the stop and
            # the loop drains once per iteration (the former loop drained
            # twice: the condition read and the state copy). Iterations
            # enqueued past the stop leave the state as the stopping
            # iteration left it (closed gate), so the outputs, `iterations`
            # and `stopped` do not depend on `check_every`.
            #
            # Lane x1b (2026-11-08): the same holds for a body that writes
            # declared state in place (a block step op): its state is
            # shadowed behind the gate (OP_LOOP_SHADOW after every body), so
            # no body op needs the gate and the loop reads its status once
            # per chunk for every body. `check_every` 0 is the chunk rule
            # (`loop_auto_chunk`, autograd/program_loop.mojo); the committed
            # count is the device's iteration register.
            var every = plan.check_every
            var chunk = 1 if plan.auto_chunk else every
            var probing = plan.auto_chunk and every > 1
            var n_state = len(buffers)
            var first_shapes = shapes.copy()
            # the register block starts at zero (kept storage holds the last loop's words)
            var words = s[].tape.reserve(s[].ex, LOOP_WORDS)
            var clear = Args()
            clear.p0 = words
            clear.f0 = Float32(0.0)
            s[].ex.launch[OP_FILL](clear, LOOP_WORDS)
            for k in range(n_state):  # driver-loop: over loop-carried state tensors (staging slots)
                # An output that is another state's words (a body that hands state j on as state k) is staged at every
                # commit (`_commit_state`): its buffer is kept storage too, of the state's first size.
                var source = value_source(body, body.outs[k])
                scratch_owned.append(False)
                if source >= 0 and source < n_state and source != k:
                    scratch.append(s[].tape.reserve(s[].ex, max(shapes[k].count(), 1)))
                    scratch_n.append(shapes[k].count())
                else:
                    scratch.append(words)
                    scratch_n.append(0)
            var mirror = List[Float32](length=LOOP_WORDS, fill=Float32(0))
            var mirror_p = FP(unsafe_from_address=Int(mirror.unsafe_ptr()))
            var register = FP(unsafe_from_address=Int(words) + 4 * LOOP_ITER)
            # lane x1: an ids iteration input reads an int32 copy of the
            # register (OP_LOOP_ITER_WORD before each iteration's condition).
            var iter_words = plan.iteration_input and body.in_kinds[n_state] == PROGRAM_IN_IDS
            if iter_words:
                register = s[].tape.reserve(s[].ex, 1)
            # lane x1: a loop with no condition ticks on a constant 1.
            var one = words
            if not plan.has_condition:
                one = s[].tape.reserve(s[].ex, 1)
                var one_host = List[Float32](length=1, fill=Float32(1.0))
                s[].ex.upload(one, FP(unsafe_from_address=Int(one_host.unsafe_ptr())), 1)
                _ = len(one_host)  # keep-alive past the staging copy
            # lane x1: the record of state 0 after every committed iteration.
            var record = words
            var per_token = shapes[0].count() if n_state > 0 else 0
            if plan.history and maximum > 0:
                # (only the rows of committed iterations are read back)
                record = s[].tape.reserve(s[].ex, max(maximum * per_token, 1))
            if plan.shadow:
                # Each shadow starts as the state before the first body.
                var params = parameter_buffers(s[], body)
                var shadowed = _shadow_mask(s[], body)
                for j in range(len(body.params)):  # driver-loop: over body parameters (declared state shadows)
                    if shadowed[j]:
                        var n = body.param_shapes[j].count()
                        var copy = s[].tape.reserve(s[].ex, max(n, 1))
                        shadow_live.append(params[j])
                        shadow_copy.append(copy)
                        shadow_n.append(n)
                        var c = Args()
                        c.p0 = params[j]
                        c.p1 = copy
                        s[].ex.launch[OP_COPY](c, n)
                    elif s[].is_state(body.params[j]):
                        append_live.append(Int(params[j]))
                        append_words.append(s[].append_words_of(Int(params[j])))
            # the loop's own storage ends here: every component runs in the slots above it
            var above = s[].tape._cursor
            var timers = LoopTimers("while_loop")
            var done = False
            #: bodies enqueued so far; never more than the bound
            var enqueued = 0
            while not done:  # driver-loop: over flag-read chunks of the bounded loop, bounded by max_iterations
                var j = 0
                while j < chunk:  # driver-loop: over loop iterations enqueued between two flag reads
                    var in_buffers = buffers.copy()
                    var in_shapes = shapes.copy()
                    if plan.iteration_input:
                        if iter_words:
                            var iw = Args()
                            iw.p0 = words
                            iw.p1 = register
                            s[].ex.launch[OP_LOOP_ITER_WORD](iw, 1)
                        in_buffers.append(register)
                        in_shapes.append(body.in_shapes[n_state])
                    var tick = Args()
                    tick.p0 = words
                    tick.p1 = one
                    tick.i0 = maximum
                    if plan.has_condition:
                        var cout = List[Int]()
                        if GRAPH_CONSTANT_FOLD and condition_fold.kept > 0:
                            # (the constants at this component's first run of the call; the mark moves above them)
                            if not condition_fold.made:
                                above = _execute_constants(s[], condition_fold, temps, above)
                            cout = _execute_rest(s[], condition_fold, condition_replay, in_buffers, in_shapes, temps,
                                                 above)
                        else:
                            cout = _execute(s[], condition, condition_replay, in_buffers, in_shapes, temps, above)
                        if len(cout) != 1 or s[].shapes[s[]._slot(cout[0])].count() != 1:
                            raise Error("control-flow condition must return one scalar")
                        tick.p1 = s[].tape.value_of(s[].ex, s[].tensors[s[]._slot(cout[0])])
                    s[].ex.launch[OP_LOOP_TICK](tick, 1)
                    _lap(s[], timers, "condition")
                    j += 1
                    var known_open = j == chunk or enqueued >= maximum
                    if known_open:
                        # at the bound the tick has stopped the loop: read it
                        # rather than enqueue a body past max_iterations
                        s[].ex.download(mirror_p, words, LOOP_WORDS)
                        s[].steps.release_parked()
                        iterations = Int(mirror[LOOP_ITER])
                        _lap(s[], timers, "read_flag")
                        if mirror[LOOP_DONE] != Float32(0.0):
                            done = True
                            break
                    var outputs = List[Int]()
                    var past_stop = False
                    try:
                        if GRAPH_CONSTANT_FOLD and body_fold.kept > 0:
                            if not body_fold.made:
                                above = _execute_constants(s[], body_fold, temps, above)
                            outputs = _execute_rest(s[], body_fold, body_replay, in_buffers, in_shapes, temps, above)
                        else:
                            outputs = _execute(s[], body, body_replay, in_buffers, in_shapes, temps, above)
                    except err:
                        if known_open:
                            raise err
                        # lane x1b: a body enqueued between two reads may
                        # run after the stop (a step op's host position past
                        # its cache, say). Read the block: when the loop had
                        # stopped, that body was never committed and the
                        # per-iteration loop would not have run it, so its
                        # error is not the loop's. Its in-place writes are
                        # undone by the closed gate's shadow.
                        s[].ex.download(mirror_p, words, LOOP_WORDS)
                        iterations = Int(mirror[LOOP_ITER])
                        if mirror[LOOP_DONE] == Float32(0.0):
                            raise err
                        past_stop = True
                    if past_stop:
                        for k in range(len(shadow_live)):  # driver-loop: over declared state shadows
                            var r = Args()
                            r.p0 = shadow_live[k]
                            r.p1 = shadow_copy[k]
                            r.p2 = words
                            s[].ex.launch[OP_LOOP_SHADOW](r, shadow_n[k])
                        enqueued += 1
                        done = True
                        break
                    enqueued += 1
                    _lap(s[], timers, "body")
                    # The gate is known open right after a read; between
                    # reads it is the device's, so shapes must hold.
                    _commit_state(s[], body, outputs, words, buffers, owned, shapes, scratch, scratch_owned, scratch_n,
                                  not known_open)
                    for k in range(len(shadow_live)):  # driver-loop: over declared state shadows
                        var sh = Args()
                        sh.p0 = shadow_live[k]
                        sh.p1 = shadow_copy[k]
                        sh.p2 = words
                        s[].ex.launch[OP_LOOP_SHADOW](sh, shadow_n[k])
                    if plan.history and maximum > 0:
                        if shapes[0].count() != per_token:
                            raise Error("ValueError: a token record needs a body that keeps state 0's shape")
                        var rec = Args()
                        rec.p0 = buffers[0]
                        rec.p1 = record
                        rec.p2 = words
                        rec.i0 = per_token
                        s[].ex.launch[OP_LOOP_APPEND](rec, per_token)
                    var advance = Args()
                    advance.p0 = words
                    s[].ex.launch[OP_LOOP_ADVANCE](advance, 1)
                    _lap(s[], timers, "commit")
                if probing and not done:
                    # The chunk rule's first iteration ran known open: keep
                    # its chunk only when the body kept every state shape.
                    probing = False
                    var kept = True
                    for k in range(n_state):  # driver-loop: over loop-carried state tensors (shape test)
                        kept = kept and shapes[k].same(first_shapes[k])
                    chunk = every if kept else 1
                    if chunk == 1 and len(shadow_live) > 0:
                        # no body runs past the stop now: no more shadow
                        # copies (their storage is the scratch tape's)
                        shadow_live.clear()
                        shadow_copy.clear()
                        shadow_n.clear()
            if enqueued > iterations:
                # lane x1b: bodies ran after the stop. Their in-place state
                # writes were undone on the device, but a block step op's
                # resident entry advanced its host integers (positions,
                # chunk fill): drop it, so the next run rebuilds it from the
                # state words the stopping iteration left.
                #
                # lane fx-kv-inplace (2026-11-18): an append-only cache is
                # not shadowed, and those bodies appended to it (a linear KV
                # cache is repacked at the new stride by every append, so
                # the committed slots moved too). Take each cache back to
                # its restored word first, while the entries still hold how
                # far the extra bodies wrote: the state then does not depend
                # on the chunk.
                if len(append_live) > 0:
                    s[].steps_append_restore(append_live, append_words)
                for k in range(len(shadow_live)):  # driver-loop: over declared state shadows
                    s[].steps_forget(Int(shadow_live[k]))
            if mirror[LOOP_BAD] != Float32(0.0):
                raise Error("control-flow condition must be finite")
            stopped = mirror[LOOP_STOPPED] != Float32(0.0)
            timers.report()
            # lane w1122 (the planner's inventory, A2): the final state and the token record come home with ONE wait
            # (`_land`); before, one wait a state tensor and one for the record. Their host arrays are in `result`
            # (a List's words do not move with it) before any copy is queued.
            var landed = List[FP](capacity=len(buffers) + 1)
            var sources = List[FP](capacity=len(buffers) + 1)
            var counts = List[Int](capacity=len(buffers) + 1)
            for k in range(len(buffers)):  # driver-loop: over final state download
                var a = HostArray(shapes[k])
                a.int_words = body.in_kinds[k] == PROGRAM_IN_IDS
                landed.append(FP(unsafe_from_address=Int(a.data.unsafe_ptr())))
                sources.append(buffers[k])
                counts.append(shapes[k].count())
                result.outputs.append(a^)
            if plan.history:
                var rows = iterations if maximum > 0 else 0
                var h = HostArray(ShapeN.matrix(rows, per_token))
                h.int_words = body.in_kinds[0] == PROGRAM_IN_IDS
                if rows > 0:
                    landed.append(FP(unsafe_from_address=Int(h.data.unsafe_ptr())))
                    sources.append(record)
                    counts.append(rows * per_token)
                result.history.append(h^)
            _land(s[], landed, sources, counts)
            s[]._code_check()  # lane w1130a: a class loss of a component, after the wait (one length test where none ran)
        else:
            var kept = s[].tape._cursor  # the inputs' slots: both components run in the ones above
            var take_body = _predicate(s[], condition, condition_replay, buffers, shapes, temps, kept)
            var outputs = _execute(s[], body, body_replay, buffers, shapes, temps, kept) if take_body else _execute(
                s[], other, other_replay, buffers, shapes, temps, kept)
            # lane w1122: the branch's outputs with ONE wait (`OpsSession.download_all`); before, one an output
            var landed = List[FP](capacity=len(outputs))
            for k in range(len(outputs)):  # driver-loop: over selected branch outputs
                var slot = s[]._slot(outputs[k])
                var a = HostArray(s[].shapes[slot])
                a.int_words = s[].int_words[slot]  # lane w878: an output of int32 words is answered as int32
                landed.append(FP(unsafe_from_address=Int(a.data.unsafe_ptr())))
                result.outputs.append(a^)
            s[].download_all(outputs, landed)
    except err:
        s[]._drop_temps(temps)
        swap(held, s[].tape)
        swap(held, s[].prog_tape)
        for k in range(len(shadow_live)):  # driver-loop: over declared state shadows (resident entries rebuild)
            s[].steps_forget(Int(shadow_live[k]))
        _free_owned(s[], buffers, owned)
        _free_owned(s[], scratch, scratch_owned)
        var message = String(err)
        var context = "program control flow after " + String(iterations) + " iterations: "
        if message.startswith("ValueError: "):
            raise Error("ValueError: " + context + message[byte=12:])
        raise Error(context + message)
    s[]._drop_temps(temps)
    swap(held, s[].tape)
    swap(held, s[].prog_tape)
    _free_owned(s[], buffers, owned)
    _free_owned(s[], scratch, scratch_owned)
    result.iterations = iterations
    result.stopped = stopped
    return result^
