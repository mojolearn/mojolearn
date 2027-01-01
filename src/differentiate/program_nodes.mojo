# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TENSORS OF A SAVED PROGRAM, for precision_plan(f=) and hold_formats(f=): its inputs, its parameters and the answer of every operation, in the order the
program makes them; their values at one point, the most any of the program's answers moves with each number, and the program run with each tensor held in
a format.

THE PARAMETERS ARE INPUTS HERE (`nodes_of`): the record with each parameter an input behind the program's own, lowered by the one lowering
(usermodel/lower.mojo), so one reverse sweep has the slope in a weight as in an input. An operation is an instruction of that plan: a reshape makes none, for
it moves no number, and a mean is its sum and a scaling.

THE STAGES, one body on every column, in float32, as the program itself runs:
  NS_SWEEP   (M) one value of the answer, forward and back          NS_GATHER  (numbers) a number, and its largest |slope| over the M sweeps
  NS_HOLD    (1) the program forward, every tensor put in its format before anything reads it
CARE: a call is two launches before the plan's own (differentiate/precision_run.mojo), or one; nothing is read home. No state."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F32
from core.session_context import sequence_ctx
from core.transfer import transfer_upload_list
from autograd.program_literals import ProgramLiterals
from differentiate.call import DqArray
from differentiate.precision_body import pc_hold_tensor
from differentiate.words import PF, PI
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.record_slopes import ProgramRecord, record_count
from usermodel.arith import word_int
from usermodel.eval import um_backward, um_forward, um_forward_placed, um_header, um_ref
from usermodel.lower import UmRecord, um_plan_header
from usermodel.words import (
    UH_CONST, UH_INST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_C, UI_DST, UI_R, UI_WORDS, uh_in_size, uh_in_slot,
)

comptime NS_SWEEP = 0
comptime NS_GATHER = 1
comptime NS_HOLD = 2

#: what a tensor is
comptime NODE_INPUT = 0
comptime NODE_PARAMETER = 1
comptime NODE_OPERATION = 2

# the table's words: four counts, then by tensor where its values lie in an evaluation, its rows, its columns, its format
comptime NT_TENSORS = 0
comptime NT_GIVEN = 1   # the inputs and the parameters, the first tensors
comptime NT_NUMBERS = 2
comptime NT_POINT = 3   # the numbers of the point, before the parameters'
comptime NT_HEAD = 4
comptime NT_EACH = 4

comptime _TPB = 64


struct ProgramNodes(Movable):
    """A program's plan and its tensors."""
    var plan: List[Float32]
    var params: List[Float32]
    var rows: List[Int]
    var cols: List[Int]
    var kinds: List[Int]
    var at: List[Int]      # by tensor: its first word in an evaluation
    var point: Int         # the numbers the program takes
    var numbers: Int       # of all tensors
    var slots: Int
    var values: Int        # the program's answer

    def __init__(out self, var plan: List[Float32], var params: List[Float32], point: Int):
        self.values = um_plan_header(plan, UH_OUTN)
        self.slots = um_plan_header(plan, UH_SLOTS)
        self.plan = plan^
        self.params = params^
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.kinds = List[Int]()
        self.at = List[Int]()
        self.point = point
        self.numbers = 0

    def give(mut self, at: Int, rows: Int, cols: Int, kind: Int):
        """One more tensor; a column is one row, as every vector is."""
        self.at.append(at)
        self.rows.append(rows if cols > 1 else 1)
        self.cols.append(cols if cols > 1 else rows)
        self.kinds.append(kind)
        self.numbers += rows * cols

    def table(self, kept: List[Int]) -> List[Int32]:
        """The words a launch reads; `kept`: each tensor's format, or none."""
        var tensors = len(self.at)
        var words = List[Int32](capacity=NT_HEAD + NT_EACH * tensors)
        words.append(Int32(tensors))
        words.append(Int32(um_plan_header(self.plan, UH_NIN)))
        words.append(Int32(self.numbers))
        words.append(Int32(self.point))
        for t in range(tensors):  # driver-loop: over the program's tensors, once a call
            words.append(Int32(self.at[t]))
            words.append(Int32(self.rows[t]))
            words.append(Int32(self.cols[t]))
            words.append(Int32(kept[t] if len(kept) > 0 else 0))
        return words^

    def places(self) -> List[Int32]:
        """By number of the tensors, one behind another: its word in an evaluation."""
        var words = List[Int32](capacity=self.numbers)
        for t in range(len(self.at)):  # driver-loop: over the program's tensors, once a call
            for k in range(self.rows[t] * self.cols[t]):  # small-loop(the structure of a small program)
                words.append(Int32(self.at[t] + k))
        return words^


def nodes_of(record: UmRecord) raises -> ProgramNodes:
    """The program's tensors (module note THE PARAMETERS ARE INPUTS HERE). Once a call."""
    var r = ProgramRecord(record.ints)
    var own = len(r.inputs)
    var many = len(r.params)
    var point = 0
    for k in range(own):  # small-loop(the program's inputs)
        point += record_count(r.inputs[k])
    for k in range(many):  # small-loop(the program's parameters)
        r.give_input(r.params[k].copy())
    for k in range(len(r.nodes)):  # driver-loop: over a small program's nodes, once per call
        for j in range(len(r.nodes[k].refs)):  # small-loop(a node's operands)
            var rf = r.nodes[k].refs[j]
            if rf < 0:
                r.nodes[k].refs[j] = own - rf - 1
            elif rf >= own:
                r.nodes[k].refs[j] = rf + many
    if r.answer < 0:
        r.answer = own - r.answer - 1
    elif r.answer >= own:
        r.answer += many
    r.params = List[List[Int]]()
    r.param_kinds = List[Int]()
    r.tail = List[Int64]()  # (the literals float32 rounded: this evaluation is float32's)
    var wide = ProgramLiterals()
    var plan = UmRecord(r.words(), record.floats.copy(), List[Float32](), ProgramLiterals(), record.what.copy()).lowered(List[Int](), wide)
    var made = ProgramNodes(plan^, record.params.copy(), point)
    for k in range(own + many):  # small-loop(the inputs, then the parameters)
        var size = um_plan_header(made.plan, uh_in_size(k))
        if size < 1:
            raise Error("ValueError: " + record.what + ": an input or a parameter without a number has no format")
        ref dims = r.inputs[k]
        var cols = dims[len(dims) - 1] if len(dims) > 0 else 1
        made.give(um_plan_header(made.plan, uh_in_slot(k)), size // cols, cols, NODE_INPUT if k < own else NODE_PARAMETER)
    var first = um_plan_header(made.plan, UH_INST)
    for s in range(um_plan_header(made.plan, UH_NINST)):  # driver-loop: over the plan's instructions, once per call
        var w = first + s * UI_WORDS
        made.give(word_int(made.plan[w + UI_DST]), word_int(made.plan[w + UI_R]), word_int(made.plan[w + UI_C]), NODE_OPERATION)
    return made^


# ================================================================================================ the cells


@always_inline
def _loaded(plan: PF, table: PI, x: PF, params: PF, ws: PF):
    """The point and the parameters into an evaluation's words."""
    var point = Int(table[unsafe_offset=NT_POINT])
    var d = 0
    for k in range(Int(table[unsafe_offset=NT_GIVEN])):  # the inputs, then the parameters
        var at = um_header(plan, uh_in_slot(k))
        for e in range(um_header(plan, uh_in_size(k))):  # one's numbers
            ws[unsafe_offset=at + e] = x[unsafe_offset=d] if d < point else params[unsafe_offset=d - point]
            d += 1


@always_inline
def ns_unit[STAGE: Int](u: Int, plan: PF, table: PI, places: PI, x: PF, params: PF, ws: PF, values: PF, slopes: PF):
    """Unit u of a stage (module note). NS_HOLD's answer goes into `values`."""
    comptime if STAGE == NS_SWEEP:
        var slots = um_header(plan, UH_SLOTS)
        var own = ws.unsafe_offset(2 * slots * u)
        _loaded(plan, table, x, params, own)
        um_forward(plan, own)
        for k in range(slots):  # the adjoints
            own[unsafe_offset=slots + k] = Float32(0)
        var answer = um_header(plan, UH_OUT)
        if answer >= 0:  # (below 0 the answer is a constant, which nothing moves)
            own[unsafe_offset=slots + answer + u] = Float32(1)
            um_backward(plan, own)
    elif STAGE == NS_GATHER:
        var slots = um_header(plan, UH_SLOTS)
        var at = Int(places[unsafe_offset=u])
        values[unsafe_offset=u] = ws[unsafe_offset=at]
        var most = Float32(0)
        for e in range(um_header(plan, UH_OUTN)):  # the program's values
            var slope = abs(ws[unsafe_offset=(2 * e + 1) * slots + at])
            if not (slope <= most):  # (a NaN is kept, and refused in words by the plan)
                most = slope
                if slope != slope:
                    break
        slopes[unsafe_offset=u] = most
    else:
        _loaded(plan, table, x, params, ws)
        var given = Int(table[unsafe_offset=NT_GIVEN])
        var at = um_header(plan, UH_INST)
        var consts = um_header(plan, UH_CONST)
        for t in range(Int(table[unsafe_offset=NT_TENSORS])):  # the tensors, in order (each reads earlier ones)
            if t >= given:
                um_forward_placed(plan, ws, t - given, 1, at, consts)
            var w = table.unsafe_offset(NT_HEAD + NT_EACH * t)
            pc_hold_tensor(Int(w[unsafe_offset=3]), ws.unsafe_offset(Int(w[unsafe_offset=0])), Int(w[unsafe_offset=1]), Int(w[unsafe_offset=2]))
        var src = um_ref(plan, ws, um_header(plan, UH_OUT))
        for e in range(um_header(plan, UH_OUTN)):  # the program's values
            values[unsafe_offset=e] = src[unsafe_offset=e]


# ================================================================================================ the host


def _host[STAGE: Int](units: Int, work: Int, plan: PF, table: PI, places: PI, x: PF, params: PF, ws: PF, values: PF, slopes: PF):
    var tasks = max(host_predict_task_count_work(units, work), 1)
    var chunk = host_predict_chunk(units, tasks)

    def task(t: Int) {imm plan, imm table, imm places, imm x, imm params, imm ws, imm values, imm slopes, imm units, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
            ns_unit[STAGE](u, plan, table, places, x, params, ws, values, slopes)

    host_parallelize(task, tasks, work)


def _floats(values: List[Float32]) -> PF:
    return PF(unsafe_from_address=Int(values.unsafe_ptr()))


def nodes_host(nodes: ProgramNodes, kept: List[Int], x: DqArray, mut values: List[Float32], mut slopes: List[Float32], held: Int):
    """On the CPU library: `values` and `slopes`, a number a number of the tensors; or, `held` an address, the program's answer there."""
    var table = nodes.table(kept)
    var places = nodes.places()
    var sweeps = nodes.values if held == 0 else 1
    var ws = List[Float32](length=2 * nodes.slots * sweeps, fill=Float32(0))
    var params = nodes.params.copy()
    if len(params) == 0:
        params.append(Float32(0))
    var table_at = PI(unsafe_from_address=Int(table.unsafe_ptr()))
    var places_at = PI(unsafe_from_address=Int(places.unsafe_ptr()))
    var given = PF(unsafe_from_address=x.at)
    if held != 0:
        var answer = PF(unsafe_from_address=held)
        _host[NS_HOLD](1, 64 * nodes.numbers, _floats(nodes.plan), table_at, places_at, given, _floats(params), _floats(ws), answer, answer)
    else:
        values = List[Float32](length=nodes.numbers, fill=Float32(0))
        slopes = List[Float32](length=nodes.numbers, fill=Float32(0))
        _host[NS_SWEEP](sweeps, 16 * nodes.numbers * sweeps, _floats(nodes.plan), table_at, places_at, given, _floats(params), _floats(ws),
                        _floats(values), _floats(slopes))
        _host[NS_GATHER](nodes.numbers, 2 * nodes.numbers * sweeps, _floats(nodes.plan), table_at, places_at, given, _floats(params), _floats(ws),
                         _floats(values), _floats(slopes))
    _ = len(table)  # each read or written through its address above
    _ = len(places)
    _ = len(ws)
    _ = len(params)
    _ = len(nodes.plan)
    _ = len(values)
    _ = len(slopes)


# ================================================================================================ the device


def ns_kernel[STAGE: Int](plan: PF, table: PI, places: PI, x: PF, params: PF, ws: PF, values: PF, slopes: PF, count: Int64):
    var u = launch_tid()
    if u >= Int(count):
        return
    ns_unit[STAGE](u, plan, table, places, x, params, ws, values, slopes)


struct NodesThere(Movable):
    """The buffers of a call on a GPU library: the tensors' values and slopes stay in them for the plan's launches."""
    var ctx: DeviceContext
    var plan: DeviceBuffer[DType.float32]
    var table: DeviceBuffer[DType.int32]
    var places: DeviceBuffer[DType.int32]
    var x: DeviceBuffer[DType.float32]
    var params: DeviceBuffer[DType.float32]
    var ws: DeviceBuffer[DType.float32]
    var values: DeviceBuffer[DType.float32]
    var slopes: DeviceBuffer[DType.float32]

    def __init__(out self, nodes: ProgramNodes, kept: List[Int], x: DqArray, held: Int, there: Bool) raises:
        """The launches of the call, queued; `held`: where hold_formats' answer goes, 0 of a plan. Waits once, for what it uploads."""
        var ctx = sequence_ctx()
        self.ctx = ctx.copy()
        var table = nodes.table(kept)
        var places = nodes.places()
        var sweeps = nodes.values if held == 0 else 1
        self.plan = transfer_upload_list[DType.float32](ctx, nodes.plan, len(nodes.plan), len(nodes.plan))
        self.table = transfer_upload_list[DType.int32](ctx, table, len(table), len(table))
        self.places = transfer_upload_list[DType.int32](ctx, places, len(places), len(places))
        self.x = lent_words[DType.float32](ctx, x.at, x.words, x.lent != 0)
        self.params = transfer_upload_list[DType.float32](ctx, nodes.params, len(nodes.params), max(len(nodes.params), 1))
        self.ws = ctx.enqueue_create_buffer[DType.float32](2 * nodes.slots * sweeps)
        if held == 0:
            self.values = ctx.enqueue_create_buffer[DType.float32](nodes.numbers)
            self.slopes = ctx.enqueue_create_buffer[DType.float32](nodes.numbers)
            self.launch[NS_SWEEP](sweeps)
            self.launch[NS_GATHER](nodes.numbers)
        else:
            self.values = answer_words[DType.float32](ctx, held, nodes.values, there)
            self.slopes = ctx.enqueue_create_buffer[DType.float32](1)
            self.launch[NS_HOLD](1)
            answer_land[DType.float32](ctx, self.values, held, nodes.values, there, MEMBER_F32)
        ctx.synchronize()
        _ = len(table)
        _ = len(places)
        _ = len(nodes.plan)
        _ = len(nodes.params)

    def launch[STAGE: Int](mut self, units: Int) raises:
        self.ctx.enqueue_function[ns_kernel[STAGE]](
            self.plan.unsafe_ptr(), self.table.unsafe_ptr(), self.places.unsafe_ptr(), self.x.unsafe_ptr(), self.params.unsafe_ptr(),
            self.ws.unsafe_ptr(), self.values.unsafe_ptr(), self.slopes.unsafe_ptr(), Int64(units),
            grid_dim=(ceildiv(max(units, 1), _TPB), 1, 1), block_dim=(_TPB, 1, 1))
