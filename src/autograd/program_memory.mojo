# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MOST MEMORY A PROGRAM'S VALUES HOLD AT ONE TIME, BEFORE IT RUNS (lanes w1353 and w1377): of an inference run
(`run_peak`) and of a training step (`step_peak`), from the values' shapes and the plans the runs are made with. Read by
Program.inspect(explain=True) and by Program.validate, which refuses a program that the device cannot hold.

NO LIFETIME IS WORKED OUT HERE. When a value's storage is handed back is the planner's answer
(autograd/program_optimize.mojo `program_placement`; `step_record` and `step_placement_of` of a step), read as the run
reads it.

WHAT IS COUNTED: the program as captured; its inputs; each operation's value while the plan holds it; a step's gradient
buffers, of the trained parameters from its start, of a value from the operation that records it or, where the plan
leaves the buffer to the backward, from the backward of its last reader to its own. A buffer that the tape lends to an
operand is counted twice, so a step's figure is a bound: at most this. The parameters are counted once, apart.
WHAT IS NOT: a kernel's own working memory, an optimizer's state, the loss fit adds, and a storage slot that stays as
large as the largest value it carried.

THE IN-PLACE FORM (lane w1390; autograd/program_optimize.mojo `in_place_operands`) is counted as the run carries it
out: the plan hands the operand of such a map back before the map, so the two are never held together here either.

WHO READS IT BESIDE THOSE TWO (lane w1390): the plans' maker (autograd/program_kept.mojo, through
autograd/program_extent.mojo), ONCE a program and once a trained set, for the words a run or a fit that the device
cannot hold is refused with before its first launch; `step_floor` is that refusal's figure for a step. No run and no
step calls a function of this file.

Host words over the program's description, once a call; serial by nature: what is held follows from what was. State:
none."""
from autograd.op_declared import op_is_view, OPC_EXPAND, OPL_SHARES
from autograd.program import OpsProgram
from autograd.program_optimize import _life, program_placement, step_placement_of, step_record
from autograd.program_step_record import GRAPH_STEP_PLACEMENT
from autograd.program_step_record import StepPlacement  # lane w1390: `step_floor` reads a step's plan
from autograd.rankn import ShapeN


struct ProgramPeak(ImplicitlyCopyable, Movable):
    """The moment of a run at which the most is held, in bytes."""
    #: False: a value's shape is not known before the run, and no figure here says anything
    var known: Bool
    var values: Int
    var gradients: Int
    var parameters: Int
    #: the operation that runs, or whose backward runs, at that moment (-1: none, the inputs alone)
    var node: Int
    #: the largest value of the program: its place among the values (the inputs, then the operations'), and its bytes
    var largest: Int
    var largest_bytes: Int

    def __init__(out self):
        self.known = False
        self.values = 0
        self.gradients = 0
        self.parameters = 0
        self.node = -1
        self.largest = -1
        self.largest_bytes = 0

    def total(self) -> Int:
        return self.values + self.gradients + self.parameters

    def meet(mut self, values: Int, gradients: Int, node: Int):
        """At operation `node` this much is held: kept where it is the most so far."""
        if values + gradients > self.values + self.gradients:
            self.values = values
            self.gradients = gradients
            self.node = node


def _sizes(p: OpsProgram, shapes: List[ShapeN], known: List[Bool], mut peak: ProgramPeak) -> List[Int]:
    """The bytes of each value (float32 or int32 words, both of four); `peak` takes the largest, the parameters' bytes, and
    whether every shape is known."""
    var sizes = List[Int](length=p.n_values(), fill=0)
    peak.known = True
    for v in range(p.n_values()):  # driver-loop: over the program's values
        if not known[v]:
            peak.known = False
            continue
        sizes[v] = 4 * shapes[v].count()
        if sizes[v] > peak.largest_bytes:
            peak.largest = v
            peak.largest_bytes = sizes[v]
    for j in range(len(p.params)):  # driver-loop: over the program's parameters
        peak.parameters += 4 * p.param_shapes[j].count()
    return sizes^


def _held(p: OpsProgram, node: Int, bytes: Int) -> Int:
    """The storage of its own that operation `node`'s value of `bytes` bytes holds: none where its words are its operand's (a
    reshape, a transpose, a detach). An expansion is kept as a copy."""
    if (_life(p, node) == OPL_SHARES and p.code[node] != OPC_EXPAND
            and op_is_view(p.code[node], p.a_at[node + 1] - p.a_at[node])):
        return 0
    return bytes


def run_peak(p: OpsProgram, shapes: List[ShapeN], known: List[Bool]) -> ProgramPeak:
    """The most an inference run of `p` holds: each value from the operation that makes it to the last that reads its
    storage (`program_placement`)."""
    var peak = ProgramPeak()
    var held = _sizes(p, shapes, known, peak)
    if not peak.known:
        return peak
    var now = 0
    for k in range(p.n_in):  # driver-loop: over the program's inputs
        now += held[k]
    peak.meet(now, 0, -1)
    var placement = program_placement(p)
    for node in range(p.n_nodes()):  # driver-loop: over the operations
        held[p.n_in + node] = _held(p, node, held[p.n_in + node])
        now += held[p.n_in + node]
        peak.meet(now, 0, node)
        for d in range(placement.dies_at[node], placement.dies_at[node + 1]):  # driver-loop: over the values that die there
            now -= held[placement.dies[d]]
    return peak


def step_peak(p: OpsProgram, shapes: List[ShapeN], known: List[Bool], trainable: List[Bool]) -> ProgramPeak:
    """The most a training step of `p` that trains `trainable` (one Bool a parameter) holds, its backward included (module
    note)."""
    var peak = ProgramPeak()
    var sizes = _sizes(p, shapes, known, peak)
    if not peak.known:
        return peak
    var n = p.n_nodes()
    var record = step_record(p, trainable)
    var plan = step_placement_of(p, record)
    var planned = GRAPH_STEP_PLACEMENT and plan.places()
    var lazily = planned and len(plan.lazy) > 0
    var now = 0
    for k in range(p.n_in):  # driver-loop: over the program's inputs
        now += sizes[k]
    var gradients = 0
    for j in range(len(p.params)):  # driver-loop: over the program's parameters
        if trainable[j]:
            gradients += 4 * p.param_shapes[j].count()
    peak.meet(now, gradients, -1)
    for node in range(n):  # driver-loop: over the operations, first to last: the forward
        var v = p.n_in + node
        now += _held(p, node, sizes[v])
        if record.flows[v] and not (lazily and plan.lazy[node]):
            gradients += sizes[v]
        peak.meet(now, gradients, node)
        if planned:
            for d in range(plan.dies_at[node], plan.dies_at[node + 1]):  # driver-loop: over the values that die there
                now -= _held(p, plan.dies[d], sizes[p.n_in + plan.dies[d]])
    if not lazily:
        return peak
    var taken = List[Bool](length=n, fill=False)
    var back = n - 1
    while back >= 0:  # driver-loop: over the operations, last to first: the backward
        if record.flows[p.n_in + back]:
            for i in range(p.a_at[back], p.a_at[back + 1]):  # driver-loop: over operand references
                var maker = p.args[i] - p.n_in
                if maker >= 0 and plan.lazy[maker] and not taken[maker]:
                    taken[maker] = True  # (its last reader is met first)
                    gradients += sizes[p.args[i]]
            peak.meet(now, gradients, back)
            if taken[back]:
                gradients -= sizes[p.n_in + back]
        back -= 1
    return peak


def step_floor(
    p: OpsProgram, shapes: List[ShapeN], known: List[Bool], trainable: List[Bool], plan: StepPlacement,
) -> ProgramPeak:
    """THE LEAST a training step of `p` holds at one time, for sure (lane w1390; what a fit is refused by before its
    first launch, autograd/program_extent.mojo `fit_refusal`): its inputs and its forward's values as `plan` holds them
    (a plan of nothing: every value to the step's end), the gradient buffers of the trained parameters, which stand from
    the step's start, and the parameters. No gradient of a value is counted: the tape may lend one buffer to two values,
    so `step_peak`'s sum is a bound from above, and a refusal by it could refuse a step that fits."""
    var peak = ProgramPeak()
    var sizes = _sizes(p, shapes, known, peak)
    if not peak.known:
        return peak
    var n = p.n_nodes()
    var planned = GRAPH_STEP_PLACEMENT and len(plan.dies_at) == n + 1
    var now = 0
    for k in range(p.n_in):  # driver-loop: over the program's inputs
        now += sizes[k]
    var gradients = 0
    for j in range(min(len(p.params), len(trainable))):  # driver-loop: over the program's parameters
        if trainable[j]:
            gradients += 4 * p.param_shapes[j].count()
    peak.meet(now, gradients, -1)
    for node in range(n):  # driver-loop: over the operations, first to last: the forward
        now += _held(p, node, sizes[p.n_in + node])
        peak.meet(now, gradients, node)
        if planned:
            for d in range(plan.dies_at[node], plan.dies_at[node + 1]):  # driver-loop: over the values that die there
                now -= _held(p, plan.dies[d], sizes[p.n_in + plan.dies[d]])
    return peak


def peak_refusal(peak: ProgramPeak, device_bytes: Int, largest: String, training: Bool) -> String:
    """Why a device of `device_bytes` bytes does not hold it, in words; empty where it does, or where the device has no such
    limit (0). Against the whole device, not what is free now: what is free at the run is not known here, and storage the
    session holds already is used again. A step's figure is a bound (module note), and its words say so."""
    if not peak.known or device_bytes <= 0 or peak.total() <= device_bytes:
        return String("")
    return (String("out of memory: ") + ("a training step of this program holds up to " if training else "a run of this program holds ")
            + String(peak.total()) + " bytes at one time and the device has " + String(device_bytes) + " in all; its largest value, "
            + String(peak.largest_bytes) + " bytes, is " + largest)
