# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Program.validate: WHAT A RUN OR A GRADIENT OF A PROGRAM WOULD MEET, KNOWN BEFORE ANYTHING RUNS (lane w1213, 2026-12-31;
docs/ARCHITECTURE.md "Reachable by a program, not only by a person"). It reads the program's words, what each operation
declares, and what the library answers about a public function; no kernel is launched, no function of the program is
called, and no tensor is read.

WHERE EACH ANSWER COMES FROM
  the operations        autograd/program_walk.mojo, the one walk that Program.inspect reads too
  what is refused       the refusals' own: a program's nodes `program_refuses_node` (capture's and a load's test), the parameters
                        `parameter_buffers` (a run's test, asked of one at a time), an operation's session and device the table
                        its refusals read (autograd/op_refusals.mojo), a call's device= `member_route_device_refusal`
  a gradient            autograd/op_facts.mojo for the session's operations. A public function's: the plan the run itself
                        would make (`OpsSession._function_plan`: the function found, its arguments bound, where it reads
                        each array; the session keeps it, so the first run finds it made) and its family's derivative rule,
                        asked through the rule door as a recorded call asks (`_function_rule`, on a copy of the plan: a
                        plan that a gradient was asked of would lend its arrays differently at a run that asks none), refused
                        in the backward's own words (`fn_guard_text`, `fn_refusal_text`)
  the graph passes      which operations: the passes themselves, each run alone on the captured description
                        (autograd/program_optimize.mojo) and compared with it. Where they are on: what the run made with
                        optimize=True, the default run and a fit's step read, asked of what makes each
                        (`program_optimize`, `program_place_fixed`, `_default_passes`): no list of switches here
  verify tests          the catalog's `describe`, called by its path as any caller calls it. This file imports nothing of the
                        catalog, and without its data the answer is "unknown"

WHAT IS NOT KNOWN IS SAID: "unknown" with its reason in the report's `unknown` list, never a guess. An estimator's gradient
and where it reads its arrays are its fitted state's answers; another device's library answers for its own functions; and
a rule that exists may still refuse at the numbers of a call (a solve that did not converge), which only the call can say.

THE CHECKS ARE A TABLE (`program_validate_json`, THE TABLE): one line a check, its name in the report and its function over
the gathered facts. A new check is a function and a line.

THE REPORT, a JSON object. Its members' names stay as they are; a new check is a new member:
  valid           bool: nothing asked is refused
  device, mode    "gpu" | "cpu"; "identical" | "fast"
  gradients       [{of, shape, status: "yes" | "no" | "zero" | "unused" | "unknown", and where it ends at an operation
                  node, op, argument, arguments_with_rules; why, but of a "yes"}]
  host_crossings  [{node, op, kind: "check" | "arrays" | "call", arrays (of "arrays"), why}]
  fusion          [{pass, nodes: [..] | "unknown", on_with_optimize, on_by_default, on_in_fit (with training alone), chains
                  (of the chain pass)}]
  guarantees      {identical, broken_by: [{node, op, why}], why (where the mode or the library promises none)}
  unverified      [path] | "unknown"
  peak_memory     {bytes (the next three added), value_bytes, gradient_bytes (0 without training), parameter_bytes, node (the
                  operation at which the most is held, -1 before the first), largest_node, largest_bytes, device_bytes (0: not
                  known)} | "unknown"
  problems        [{error, node, op, message, alternatives: what would be taken instead: the arguments that have a derivative, the
                  device that runs the operation}]; node and op are absent from one about the program as a whole
  unknown         [{check, node, op, why}]: the reason of every "unknown" above

THE ERROR IDENTIFIERS are the library's own names for its refusals (core/error_identifiers.mojo `error_rows`), written here as
text (`error` of a problem).

COST: its own call; a run, a fit and an inspect do nothing more than before. Host work over the program's words, once a
call. Serial by nature: each operation's answers follow from those of the operations before it (or, for gradients, after
it). State: none of its own; the session keeps the function plans and the default run's description, which it would have made
at the first run. Unsafe memory operations: the address of the words each of its two C calls writes (`_function_flags`,
`_verify_tests`), as core/verify_c.mojo's."""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.column_forward import column_call7
from core.device_route import DEVICE_CPU, device_code, device_refusal
from core.fn_entry_kit import fn_field_dims
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, member_route_device_refusal
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.native_json_value import (
    JsonDoc, JSON_NUMBER, json_add_bool, json_add_int, json_add_string, json_add_array, json_add_object, json_push, json_put,
    json_parse, json_member, json_count, json_item, json_kind, json_number_int,
)
from core.result_store import result_at
from core.session_context import sequence_ctx
from core.verify_c import (
    verify_c_function_call, verify_c_function_find, verify_c_result_free, VERIFY_C_FUNCTION_DESCRIBE, _entry,
)
from sequence.exec_trait import Exec
from autograd.function_args import FN_ARG_INPUT, FN_ARG_CONST, FN_ARG_STATE, FN_ARG_STATE_HELD, FN_ARG_TEXT
from autograd.function_node import FnPlan, _fn_text, fn_guard_text, fn_refusal_text
from autograd.function_node_words import FN_EXTENT_NONE, FnGuard
from autograd.function_rules import fn_rule_programs, fn_rule_words
from autograd.member_node import MEMBER_NONE
from autograd.op_declared import (
    op_declares, op_family, OPF_FUNCTION, OPD_CHAIN_PAIR, OPD_SHAPE_WORDS, OPD_WORD_MAP, OPC_CHAIN, OPC_COPY, OPC_DETACH,
    OPC_RESHAPE,
)
from autograd.op_facts import (
    op_answers_ids, op_gradient, op_operand_name, op_reads_back, op_refusal,
    GRAD_FLOWS, GRAD_STOPS, GRAD_REFUSED, GRAD_BARRED, GRAD_UNKNOWN, GRAD_ZERO,
)
from autograd.op_refusals import INFERENCE_ONLY_WORDS, op_draws, op_gpu_only, op_inference_only
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram, PROGRAM_IN_IDS, PROGRAM_PARAM_WEIGHT, program_refuses_node
from autograd.program_inference_metadata import ProgramOptimization
from autograd.program_kept import (
    GRAPH_DEFAULT_PASSES, GRAPH_DUPLICATES, GRAPH_STEP_DESCRIPTION, _default_passes, program_place_fixed,
)
from autograd.program_memory import peak_refusal, run_peak, step_peak
from autograd.program_optimize import _duplicates, _fuse_chains, _hoist_word_maps, _views, program_optimize
from autograd.program_runtime import parameter_buffers
from autograd.program_tools import _same_node
from autograd.program_shapes import _shape_if_said
from autograd.program_walk import ProgramWalk, WALK_SCAN, WALK_SCAN_CKPT, WALK_CHECKPOINT, json_shape
from autograd.rankn import ShapeN, rn_broadcast
from autograd.rule_door import RULE_T_SOLVER
from autograd.session_parts import _json_text

#: the method's number among the program's queries (after autograd/session_parts.mojo SESSION_Q_PROGRAM_IO_LAYOUT, 2022). Here,
#: where the one unit that serves it reads it: that file is compiled into every unit that holds a session
comptime SESSION_Q_PROGRAM_VALIDATE = 2023

#: the refusals' identifiers (module note, THE ERROR IDENTIFIERS)
comptime ERROR_GRADIENT: StaticString = "UNSUPPORTED_GRADIENT"
comptime ERROR_DEVICE: StaticString = "NO_DEVICE_FORM"
comptime ERROR_OPERATION: StaticString = "UNSUPPORTED_OPERATION"
comptime ERROR_ARGUMENT: StaticString = "INVALID_ARGUMENT"
comptime ERROR_MEMORY: StaticString = "OUT_OF_MEMORY"

#: the node of a function (autograd/function_node_words.mojo OPS_FUNCTION) and of one more output of its call
comptime _FUNCTION = 310
comptime _FUNCTION_OUTPUT = 311
#: a device bit of a function's description (capi/mojolearn_core.h: 1 << MOJOLEARN_DEVICE_GPU)
comptime _GPU_BIT = 1
#: core/function_call.mojo FUNCTION_PROCESS_STATE, restated (a session's units compile nothing of the call:
#: autograd/function_node.mojo): the flag of a function that reads or writes process state
comptime _PROCESS_STATE = 536870912


struct FunctionFacts(Copyable, Movable):
    """What the library answers about one function's node: the plan of its call, read, and its rule."""
    var visit: Int
    var path: String
    #: why no plan can be made of it (an unknown function, an argument it does not take): the run raises the same words
    var error: String
    var member: Bool
    #: whether this library runs it at all; on its GPU; whether the call itself asks for device='cpu'
    var served: Bool
    var kernel: Bool
    var asks_cpu: Bool
    #: why this library refuses the device= the call itself gives, in the call's own words ("": it does not)
    var device_refusal: String
    #: the array arguments it reads in host memory (a GPU library's answer)
    var host_arrays: List[String]
    #: it reads or writes the process's own state, so two equal calls may answer differently
    var process_state: Bool
    #: whether it has a derivative rule for these arguments; by argument given as a tensor: its name, the operand it
    #: is, what the rule gives it: 1 a gradient, -1 none, 0 not known before the call, and why none, where the rule says
    var rule: Bool
    var names: List[String]
    var operands: List[Int]
    var gives: List[Int]
    var whys: List[String]
    #: what the rule's family adds about it
    var words: String

    def __init__(out self, visit: Int):
        self.visit = visit
        self.path = String("")
        self.error = String("")
        self.member = False
        self.served = True
        self.kernel = True
        self.asks_cpu = False
        self.device_refusal = String("")
        self.host_arrays = List[String]()
        self.process_state = False
        self.rule = False
        self.names = List[String]()
        self.operands = List[Int]()
        self.gives = List[Int]()
        self.whys = List[String]()
        self.words = String("")

    def argument(mut self, var name: String, operand: Int):
        """One argument given as a tensor: nothing is known of its gradient but that a function without a rule has none."""
        self.names.append(name^)
        self.operands.append(operand)
        self.gives.append(0 if self.rule else -1)
        self.whys.append(String(""))

    def refused_argument(self, operand: Int) -> Int:
        """Which argument given as operand `operand` the rule gives no gradient, else the first given as it (-1: none)."""
        var found = -1
        for k in range(len(self.names)):  # small-loop(one function's arguments)
            if self.operands[k] == operand and (found < 0 or (self.gives[k] < 0 and self.gives[found] >= 0)):
                found = k
        return found

    def gradient(self, operand: Int) -> Int:
        """What a backward does with operand `operand` of the function's node (GRAD_*)."""
        if self.error.byte_length() > 0 or self.member:
            return GRAD_UNKNOWN
        if not self.rule:
            return GRAD_REFUSED
        var known = False
        var all_given = True
        for k in range(len(self.names)):  # small-loop(one function's array arguments)
            if self.operands[k] != operand:
                continue
            known = True
            if self.gives[k] < 0:
                return GRAD_REFUSED
            all_given = all_given and self.gives[k] > 0
        return GRAD_FLOWS if known and all_given else GRAD_UNKNOWN


struct ProgramValidation(Movable):
    """What was asked, and the facts every check reads. A VALUE here is the program's reference made a place in one list:
    its inputs, its operations' values, then its parameters (`place`)."""
    var walk: ProgramWalk
    var values: Int
    #: what was asked: the device and the mode in words, whether the device is this library's own
    var gpu: Bool
    var here: Bool
    var identical: Bool
    var training: Bool
    #: the values whose gradient is asked, and their names
    var wanted: List[Int]
    var wanted_names: List[String]
    #: by input its name
    var input_names: List[String]
    #: by value: it holds integers; its shape, where the program's words say it
    var ids: List[Bool]
    var shapes: List[ShapeN]
    var known: List[Bool]
    #: by parameter: why a run refuses it ("": it does not); it holds integers now
    var parameter_refusal: List[String]
    var parameter_ids: List[Bool]
    #: the program's default run reads a description the graph passes rewrote
    var run_rewritten: Bool
    var functions: List[FunctionFacts]
    #: by visit, its place in `functions` (-1: no function)
    var function_of: List[Int]
    #: what a backward does with each recorded reference of the program (GRAD_*), and the operation that reads it
    var edges: List[Int]
    var reader: List[Int]
    #: by value, what a gradient on its way to it meets: an output depends on it through recorded operations (so a backward
    #: walks to it); an output it reaches by rules alone; the first reference whose gradient is refused, is not known, and
    #: stops there (-1: none)
    var walked: List[Bool]
    var flows: List[Bool]
    var refused: List[Int]
    var unsure: List[Int]
    var stopped: List[Int]
    #: the report's problems and what it does not know, as their JSON rows' parts
    var problem_error: List[String]
    var problem_visit: List[Int]
    var problem_text: List[String]
    var problem_alternatives: List[List[String]]
    var unknown_check: List[String]
    var unknown_visit: List[Int]
    var unknown_text: List[String]

    def __init__(out self, p: OpsProgram):
        self.walk = ProgramWalk(p.copy())
        self.walk.nested()
        self.values = p.n_values()
        var places = p.n_values() + len(p.params)
        self.gpu = not MEMBER_ROUTE_COLUMN_HOST
        self.here = True
        self.identical = MEMBER_ROUTE_MODE == 1
        self.training = False
        self.wanted = List[Int]()
        self.wanted_names = List[String]()
        self.input_names = List[String]()
        self.ids = List[Bool](length=places, fill=False)
        self.shapes = List[ShapeN](length=places, fill=ShapeN.scalar())
        self.known = List[Bool](length=places, fill=False)
        self.parameter_refusal = List[String](length=len(p.params), fill=String(""))
        self.parameter_ids = List[Bool](length=len(p.params), fill=False)
        self.run_rewritten = False
        self.functions = List[FunctionFacts]()
        self.function_of = List[Int](length=self.walk.count(), fill=-1)
        self.edges = List[Int](length=len(p.args), fill=GRAD_UNKNOWN)
        self.reader = List[Int](length=len(p.args), fill=0)
        self.walked = List[Bool](length=places, fill=False)
        self.flows = List[Bool](length=places, fill=False)
        self.refused = List[Int](length=places, fill=-1)
        self.unsure = List[Int](length=places, fill=-1)
        self.stopped = List[Int](length=places, fill=-1)
        self.problem_error = List[String]()
        self.problem_visit = List[Int]()
        self.problem_text = List[String]()
        self.problem_alternatives = List[List[String]]()
        self.unknown_check = List[String]()
        self.unknown_visit = List[Int]()
        self.unknown_text = List[String]()

    def place(self, reference: Int) -> Int:
        return reference if reference >= 0 else self.values - reference - 1

    def problem(mut self, error: StaticString, visit: Int, var text: String):
        """One reason the program is not valid as asked; `visit` -1: of the program as a whole. What one device does not run, the
        other does."""
        var other = List[String]()
        if error == ERROR_DEVICE:
            other.append(String("cpu") if self.gpu else String("gpu"))
        self.problem_with(error, visit, text^, other^)

    def problem_with(mut self, error: StaticString, visit: Int, var text: String, var alternatives: List[String]):
        """The same, with what would be taken instead: the arguments that have a derivative, the device that runs the operation."""
        self.problem_error.append(String(error))
        self.problem_visit.append(visit)
        self.problem_text.append(text^)
        self.problem_alternatives.append(alternatives^)

    def unknown(mut self, check: StaticString, visit: Int, var text: String):
        self.unknown_check.append(String(check))
        self.unknown_visit.append(visit)
        self.unknown_text.append(text^)

    def name_of(self, v: Int) -> String:
        """What a report calls visit `v`: the function's path, else the operation's name."""
        if self.function_of[v] >= 0 and self.functions[self.function_of[v]].path.byte_length() > 0:
            return self.functions[self.function_of[v]].path.copy()
        return self.walk.op[v].copy()

    # ------------------------------------------------------------ what was asked

    def ask(
        mut self, p: OpsProgram, input_names: List[String], device: String, mode: String, training: Bool, wrt: SchemaValue,
    ) raises:
        """The call's arguments. After `read_parameters`: the parameters a training trains are the ones that may be."""
        if device == "gpu" or device == "cpu":
            self.here = (device == "gpu") == self.gpu
            self.gpu = device == "gpu"
        elif device != "None":
            raise Error("ValueError: device must be 'gpu', 'cpu' or None, got '" + device + "'")
        if mode == "fast" or mode == "identical":
            self.identical = mode == "identical"
        elif mode != "None":
            raise Error("ValueError: mode must be 'identical', 'fast' or None, got '" + mode + "'")
        self.training = training
        for k in range(p.n_in):  # driver-loop: over the program's inputs (names)
            self.input_names.append(input_names[k].copy() if k < len(input_names) else String("input") + String(k))
        var asked = List[String]()
        if wrt.kind == SCHEMA_VALUE_TEXT:
            asked = wrt.texts.copy()
            if len(asked) == 0 and wrt.text.byte_length() > 0:
                asked.append(wrt.text.copy())  # (one name given alone)
        elif wrt.kind != SCHEMA_VALUE_NONE and (len(wrt.numbers) > 0 or len(wrt.exact) > 0):
            raise Error("TypeError: wrt takes a list of names: the program's inputs and parameters, as the report writes them")
        elif wrt.kind == SCHEMA_VALUE_NONE and training:
            for j in range(len(p.params)):  # driver-loop: over the program's parameters
                if not self.parameter_ids[j] and p.param_kind(j) == PROGRAM_PARAM_WEIGHT:
                    self.wanted.append(self.values + j)
                    self.wanted_names.append(String("parameter") + String(j))
        for q in range(len(asked)):  # driver-loop: over the names asked
            var found = -1
            for k in range(p.n_in):  # driver-loop: over the program's inputs (names)
                if self.input_names[k] == asked[q]:
                    found = k
            for j in range(len(p.params)):  # driver-loop: over the program's parameters (names)
                if found < 0 and asked[q] == String("parameter") + String(j):
                    found = self.values + j
            if found < 0:
                var listed = String("")
                for k in range(p.n_in):  # driver-loop: over the program's inputs (refusal path only)
                    listed += (", " if k > 0 else "") + self.input_names[k]
                if len(p.params) > 0:
                    listed += ", parameter0"
                if len(p.params) > 1:
                    listed += String(" to parameter") + String(len(p.params) - 1)
                raise Error("ValueError: wrt: the program has no input or parameter '" + asked[q] + "' (it has: " + listed + ")")
            self.wanted.append(found)
            self.wanted_names.append(asked[q].copy())

    # ------------------------------------------------------------ the facts

    def read_values(mut self, p: OpsProgram):
        """Which values hold integers, and the shapes the program's words say. First to last operation."""
        for k in range(p.n_in):  # driver-loop: over the program's inputs
            self.ids[k] = p.in_kinds[k] == PROGRAM_IN_IDS
            self.shapes[k] = p.in_shapes[k]
            self.known[k] = True
        for j in range(len(p.params)):  # driver-loop: over the program's parameters
            self.ids[self.values + j] = self.parameter_ids[j]
            self.shapes[self.values + j] = p.param_shapes[j]
            self.known[self.values + j] = True
        for k in range(len(p.outs)):  # driver-loop: over the program's outputs
            if p.outs[k] >= p.n_in:
                self.shapes[p.outs[k]] = p.out_shapes[k]
                self.known[p.outs[k]] = True
                if k < len(p.out_ids) and p.out_ids[k] != 0:
                    self.ids[p.outs[k]] = True
        for node in range(p.n_nodes()):  # driver-loop: over the operations
            var held = List[Bool]()
            for j in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
                self.reader[j] = node
                held.append(self.ids[self.place(p.args[j])])
            var v = p.n_in + node
            self.ids[v] = self.ids[v] or op_answers_ids(p, node, held)
            if not self.known[v]:
                self._shape(p, node)

    def _shape(mut self, p: OpsProgram, node: Int):
        """The shape of operation `node`'s value where what it declares and its words say it: a map's operand's, a pair's
        broadcast, a reshape's own words. Any other operation's stays unknown."""
        var first = p.a_at[node]
        var operands = p.a_at[node + 1] - first
        if operands < 1 or not self.known[self.place(p.args[first])]:
            return
        var v = p.n_in + node
        var said = op_declares(p.code[node])
        var shape = self.shapes[self.place(p.args[first])]
        if (said & OPD_CHAIN_PAIR) != 0 and operands == 2:
            var other = self.place(p.args[first + 1])
            if not self.known[other]:
                return
            try:
                shape = rn_broadcast(shape, self.shapes[other])
            except:
                return
        elif p.code[node] == OPC_RESHAPE and p.i_at[node + 1] - p.i_at[node] == 2:
            shape = ShapeN.matrix(p.ints[p.i_at[node]], p.ints[p.i_at[node] + 1])
        elif (said & OPD_SHAPE_WORDS) != 0:  # (the rank-N reshape: a mode word, then the dims)
            var dims = List[Int]()
            for i in range(p.i_at[node] + 1, p.i_at[node + 1]):  # small-loop(at most eight axes)
                if p.ints[i] <= 0:
                    return
                dims.append(p.ints[i])
            if len(dims) == 0 or p.ints[p.i_at[node]] != 0:
                return
            try:
                shape = ShapeN.of(dims)
            except:
                return
        elif not (((said & OPD_WORD_MAP) != 0 and operands == 1) or p.code[node] == OPC_DETACH or p.code[node] == OPC_COPY):
            return
        self.shapes[v] = shape
        self.known[v] = True

    def read_edges(mut self, p: OpsProgram):
        """What a backward does with every recorded reference of the program."""
        # an operation that runs a program of its own refuses a gradient through a function inside it, once it is asked
        var inside = List[Bool](length=p.n_nodes(), fill=False)
        for v in range(self.walk.own(), self.walk.count()):  # driver-loop: over the operations of the nested programs
            var code = self.walk.code(v)
            var holder = p.code[self.walk.node[v]]
            if ((code == _FUNCTION or op_draws(code))
                    and (holder == WALK_SCAN or holder == WALK_SCAN_CKPT or holder == WALK_CHECKPOINT)):
                inside[self.walk.node[v]] = True
        for node in range(p.n_nodes()):  # driver-loop: over the operations
            for j in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
                var edge = op_gradient(p, node, j - p.a_at[node])
                if self.ids[self.place(p.args[j])]:
                    edge = GRAD_STOPS
                elif p.code[node] == _FUNCTION and self.function_of[node] >= 0:
                    edge = self.functions[self.function_of[node]].gradient(j - p.a_at[node])
                elif p.code[node] == _FUNCTION_OUTPUT:
                    # one more output of a function's call: a function without a rule is refused at its own node; one
                    # with a rule binds it for this output when the call has answered
                    var maker = p.args[j] - p.n_in
                    if maker >= 0 and self.function_of[maker] >= 0:
                        ref f = self.functions[self.function_of[maker]]
                        edge = GRAD_UNKNOWN if f.rule or f.member or f.error.byte_length() > 0 else GRAD_FLOWS
                elif (edge == GRAD_FLOWS or edge == GRAD_ZERO) and inside[node]:
                    edge = GRAD_UNKNOWN
                self.edges[j] = edge

    def read_backward(mut self, p: OpsProgram):
        """ONE WALK FOR EVERY VALUE, last operation to first: what a gradient from the program's outputs meets on its way to
        each value. A value's readers stand after it, so its own answer is whole when its operation is reached."""
        for k in range(len(p.outs)):  # driver-loop: over the program's outputs
            var at = self.place(p.outs[k])
            if not self.ids[at]:
                self.walked[at] = True
                self.flows[at] = True
        var node = p.n_nodes() - 1
        while node >= 0:  # driver-loop: over the operations, last to first
            var v = p.n_in + node
            var reached = self.walked[v]
            for j in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
                var at = self.place(p.args[j])
                var edge = self.edges[j]
                if edge == GRAD_FLOWS or edge == GRAD_ZERO:
                    # the operation's value requires a gradient where the operand does, so a refusal further on is met either
                    # way: the refusal asks what requires one, not whether the number would be zero
                    self.walked[at] = self.walked[at] or reached
                    self.refused[at] = _first(self.refused[at], self.refused[v])
                    self.unsure[at] = _first(self.unsure[at], self.unsure[v])
                    if edge == GRAD_ZERO:
                        self.stopped[at] = _first(self.stopped[at], j)
                    else:
                        self.flows[at] = self.flows[at] or self.flows[v]
                        self.stopped[at] = _first(self.stopped[at], self.stopped[v])
                elif edge == GRAD_STOPS:
                    self.stopped[at] = _first(self.stopped[at], j)
                elif edge == GRAD_BARRED or (edge == GRAD_REFUSED and reached):
                    self.refused[at] = _first(self.refused[at], j)
                elif edge == GRAD_UNKNOWN and reached:
                    self.unsure[at] = _first(self.unsure[at], j)
            node -= 1


def _first(a: Int, b: Int) -> Int:
    """The earlier of two references (-1: none), so of the earlier operation."""
    if a < 0:
        return b
    return a if b < 0 else min(a, b)


# ---------------------------------------------------------------- the session's answers


def read_parameters[E: Exec & Movable & Deinitable](mut s: OpsSession[E], p: OpsProgram, mut r: ProgramValidation):
    """Which parameters a run refuses, by the run's own test of them (`parameter_buffers`, of a program of the one parameter,
    so that the refusal names it), and which hold integers."""
    for j in range(len(p.params)):  # driver-loop: over the program's parameters
        var one = OpsProgram()
        one.params.append(p.params[j])
        one.param_shapes.append(p.param_shapes[j])
        try:
            _ = parameter_buffers(s, one)
            r.parameter_ids[j] = s.int_words[s._slot(p.params[j])]
        except error:
            r.parameter_refusal[j] = String(error)


def read_default_run[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pi: Int, mut r: ProgramValidation):
    """Whether the default run of program `pi` (an index) reads a rewritten description: the one its first run would make,
    made by the same call and kept for it."""
    program_place_fixed(s, pi)
    r.run_rewritten = len(s.program_replays[pi][0].fixed) > 0


def _function_flags(function: Int) raises -> Int:
    """The flags word of function `function` (mojolearn_function_describe): whether it reads or writes process state."""
    var words = List[Int64](length=1, fill=Int64(0))
    var rc = column_call7(_entry(VERIFY_C_FUNCTION_DESCRIBE), function, 0, 0, 0, 0, 0, Int(words.unsafe_ptr()))
    var flags = Int(words[0])
    _ = len(words)  # written through its address above
    return flags if rc == 0 else 0


def read_functions[E: Exec & Movable & Deinitable](mut s: OpsSession[E], p: OpsProgram, mut r: ProgramValidation) raises:
    """The facts of every function's node, the ones of the programs that operations hold included."""
    for v in range(r.walk.count()):  # driver-loop: over the operations
        if r.walk.code(v) != _FUNCTION:
            continue
        var f = FunctionFacts(v)
        try:
            _read_function(s, p, r, v, f)
        except error:
            f.error = String(error)
        r.function_of[v] = len(r.functions)
        r.functions.append(f^)


def _read_function[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, r: ProgramValidation, v: Int, mut f: FunctionFacts,
) raises:
    var words = r.walk.ints_of(v)
    var at = 3
    f.path = _fn_text(words, at, "the function's path")
    var which = s.fnn.find(words)
    if which < 0:
        # the plan the program's first run would make, by the same call, kept for it
        var made = s._function_plan(words)
        which = s.fnn.add(made^)
    var plan = s.fnn.plans[which].copy()
    f.member = plan.member.kind != MEMBER_NONE
    if f.member:
        return
    f.served = plan.devices != 0
    f.kernel = (plan.devices & _GPU_BIT) != 0
    for j in range(len(plan.keys)):  # small-loop(the function's named values)
        if plan.keys[j] == "device" and plan.values[j].kind == SCHEMA_VALUE_TEXT:
            # the call's own admission of the device it is given (core/function_call.mojo). device='cpu' is served on a GPU
            # library too: its C entry hands the call to the CPU library beside it, and the route's words are never seen
            var asked = device_code(plan.values[j].text)
            if asked < 0:
                device_refusal("'" + plan.values[j].text + "'")
            f.asks_cpu = asked == DEVICE_CPU
            if not f.asks_cpu:
                f.device_refusal = member_route_device_refusal(asked)
    f.process_state = (_function_flags(plan.function) & _PROCESS_STATE) != 0
    comptime if E.IS_DEVICE:
        for k in range(len(plan.array_keys)):  # small-loop(the function's array arguments)
            var form = plan.args.forms[k]
            if (form == FN_ARG_CONST or form == FN_ARG_STATE or form == FN_ARG_STATE_HELD or form == FN_ARG_TEXT
                    or plan.reads(k) != 0):
                continue  # (numbers of the call and texts are no tensor of the session)
            if plan.array_keys[k] not in f.host_arrays:
                f.host_arrays.append(plan.array_keys[k].copy())
    if len(r.wanted) == 0:
        return
    s._function_rule(plan)  # (`plan` is this call's own copy)
    f.rule = plan.rule >= 0
    for k in range(len(plan.array_keys)):  # small-loop(the function's array arguments)
        if plan.args.forms[k] == FN_ARG_INPUT:
            f.argument(plan.array_keys[k].copy(), plan.array_inputs[k])
    var arrays = len(f.names)
    for j in range(len(plan.args.value_at)):  # small-loop(the tensors that stand for values)
        f.argument(plan.keys[plan.args.value_at[j]].copy(), plan.args.value_inputs[j])
    try:
        f.words = fn_rule_words(plan.name)
    except:
        f.words = String("")
    if f.rule and arrays == len(f.names):
        _ask_rule(p, r, v, plan, f)


def _ask_rule(p: OpsProgram, r: ProgramValidation, v: Int, plan: FnPlan, mut f: FunctionFacts):
    """WHICH ARGUMENTS THE RULE SERVES: the rule is bound once for each argument alone, as a call whose only gradient is
    that argument's binds it (autograd/ops_api.mojo `_function_bound`), and its programs are dropped. An argument it does
    not serve while it serves another is one it has no derivative for. Where the binding reads what only a call knows (an
    operand's shape the words do not say, a solver's step count, which output answers), every answer stays 0."""
    if (r.walk.holder[v] != 0 or plan.extent_kind != FN_EXTENT_NONE or (plan.rule_traits & RULE_T_SOLVER) != 0
            or (plan.primary < 0 and len(plan.out_names) != 1)):
        return
    var node = r.walk.at[v]
    var shapes = List[ShapeN]()
    var ids = List[Bool]()
    var whole = ShapeN.scalar()
    var answer_known = r.known[p.n_in + node]
    try:
        for j in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
            var at = r.place(p.args[j])
            if not r.known[at]:
                return
            shapes.append(r.shapes[at])
            ids.append(r.ids[at])
        var numbers = plan.args.rule_numbers()
        for k in range(len(numbers)):  # small-loop(the call's arrays of numbers)
            shapes.append(ShapeN.of(fn_field_dims(numbers[k])))
            ids.append(False)
        if answer_known:
            whole = r.shapes[p.n_in + node]
        else:
            # (an elementwise function's answer; for another a stand-in, which decides no argument against another)
            for k in range(len(shapes)):  # small-loop(the operands)
                whole = rn_broadcast(whole, shapes[k])
    except:
        return
    var served = 0
    var said = False  # the rule gave a reason of its own for an argument it does not serve
    for k in range(len(f.names)):  # small-loop(the arguments given as tensors)
        if ids[f.operands[k]]:
            continue
        var needs = List[Bool](length=len(shapes), fill=False)
        needs[f.operands[k]] = True
        var forward = OpsProgram()
        var backward = OpsProgram()
        var saved = List[Int]()
        var guard = FnGuard()
        try:
            if fn_rule_programs(plan.rule, plan.name, plan.arguments, plan.keys, plan.values, plan.array_keys,
                                plan.array_inputs, shapes, ids, needs, max(plan.primary, 0), MEMBER_F32, whole, 0, forward,
                                backward, saved, guard):
                f.gives[k] = 1
                served += 1
            else:
                f.gives[k] = -1
                f.whys[k] = guard.text.copy()
                said = said or guard.text.byte_length() > 0
        except:
            f.gives[k] = 0
    if served == 0 and (not said or not answer_known):
        # it served none, and said no reason or was asked with a stand-in: what it lacks may be the call's own
        for k in range(len(f.gives)):  # small-loop(the arguments given as tensors)
            f.gives[k] = 0


# ---------------------------------------------------------------- the checks (module note, THE CHECKS ARE A TABLE)


def _at_visit(r: ProgramValidation, mut doc: JsonDoc, row: Int, v: Int):
    """The operation a row is about: its number in the program and its name; neither for the program as a whole."""
    if v < 0:
        return
    json_put(doc, row, "node", json_add_int(doc, r.walk.node[v]))
    json_put(doc, row, "op", json_add_string(doc, r.name_of(v)))


def _identifier(refusal: String) -> StaticString:
    """The identifier of a call's own refusal by its class word, as core/error_identifiers.mojo `ERROR_KINDS` reads it."""
    if refusal.startswith("NotImplementedError") or refusal.startswith("AttributeError"):
        return ERROR_OPERATION
    return ERROR_ARGUMENT


def check_admission(p: OpsProgram, mut r: ProgramValidation, mut doc: JsonDoc) -> Int:
    """valid: every operation is one the run would admit on the device asked (and, where a gradient is asked, in a session
    that records), and every parameter is still there. Its entry is settled last (`program_validate_json`): a gradient that
    is refused makes the request not valid too."""
    for j in range(len(p.params)):  # driver-loop: over the program's parameters
        if r.parameter_refusal[j].byte_length() > 0:
            var text = String("parameter") + String(j) + ": " + r.parameter_refusal[j]
            r.problem(ERROR_ARGUMENT, -1, text^)
    for q in range(len(r.walk.damaged)):  # driver-loop: over the operations whose own program cannot be read
        var where = r.walk.damaged[q]  # (copies first: `problem` takes `r` mutably)
        var damage = r.walk.damage[q].copy()
        r.problem(_identifier(damage), where, damage.copy())
    var recorded = r.training or len(r.wanted) > 0
    for v in range(r.walk.count()):  # driver-loop: over the operations
        var code = r.walk.code(v)
        var name = r.walk.op[v].copy()
        if code <= 0 or name.startswith("op_") or program_refuses_node(code, r.walk.operands(v)):
            r.problem(ERROR_OPERATION, v, String("operation code ") + String(code) + " is none a program can run")
        elif not r.gpu and op_gpu_only(code):
            r.problem(ERROR_DEVICE, v, name + " runs in a GPU session")
        elif recorded and op_inference_only(code):
            r.problem(ERROR_OPERATION, v, name + INFERENCE_ONLY_WORDS)
        elif r.function_of[v] >= 0:
            var f = r.functions[r.function_of[v]].copy()
            if f.error.byte_length() > 0:
                r.problem(_identifier(f.error), v, f.error.copy())
            elif not r.here:
                r.unknown("valid", v, String("whether the other device's library runs ") + f.path + " is that library's answer: "
                          + "validate the program in a session of that device")
            elif f.device_refusal.byte_length() > 0:
                r.problem(ERROR_DEVICE, v, f.device_refusal.copy())
            elif not f.member and not f.served and not r.gpu:
                r.problem(ERROR_DEVICE, v, f.path + " has no CPU form in this library")
    return json_add_bool(doc, True)


def check_gradients(p: OpsProgram, mut r: ProgramValidation, mut doc: JsonDoc) -> Int:
    """gradients: for each input or parameter asked, whether a gradient of the outputs reaches it, and if not, at which
    operation it ends and which arguments of that operation do have a rule."""
    var rows = json_add_array(doc)
    if r.training and len(p.outs) != 1:
        r.problem(ERROR_ARGUMENT, -1, String("training takes a program of one output, which the loss reads; this one has ")
                  + String(len(p.outs)))
    if r.training and len(r.wanted) == 0:
        r.problem(ERROR_ARGUMENT, -1, String("training names no floating-point parameter of the program to train"))
    for q in range(len(r.wanted)):  # driver-loop: over the gradients asked
        var at = r.wanted[q]
        var row = json_add_object(doc)
        json_put(doc, row, "of", json_add_string(doc, r.wanted_names[q]))
        json_put(doc, row, "shape", json_shape(doc, r.shapes[at]))
        var status: StaticString = "unused"
        var ends = -1
        var why = String("no output of the program depends on it")
        if r.ids[at]:
            status = "no"
            why = String("it holds integers, which take no gradient")
        elif at >= r.values and p.param_kind(at - r.values) != PROGRAM_PARAM_WEIGHT:
            status = "no"
            why = String("it is state that the program writes in place, which takes no gradient")
        elif r.refused[at] >= 0:
            status = "no"
            ends = r.refused[at]
            why = _refusal(r, p, ends)
        elif r.unsure[at] >= 0:
            status = "unknown"
            ends = r.unsure[at]
            why = _unsure(r, p, ends)
        elif r.flows[at]:
            status = "yes"
            why = String("")
        elif r.stopped[at] >= 0:
            status = "zero"
            ends = r.stopped[at]
            why = String("the operation passes no gradient back to this argument, so the gradient is zero")
        json_put(doc, row, "status", json_add_string(doc, String(status)))
        var served = List[String]()
        if ends >= 0:
            var node = r.reader[ends]
            _at_visit(r, doc, row, node)
            json_put(doc, row, "argument", json_add_string(doc, _argument(r, p, ends)))
            served = _served(r, p, node)
            var listed = json_add_array(doc)
            for k in range(len(served)):  # small-loop(one operation's arguments)
                json_push(doc, listed, json_add_string(doc, served[k]))
            json_put(doc, row, "arguments_with_rules", listed)
        if why.byte_length() > 0:
            json_put(doc, row, "why", json_add_string(doc, why))
        json_push(doc, rows, row)
        var where = -1  # (copies first: `problem` and `unknown` take `r` mutably)
        if ends >= 0:
            where = r.reader[ends]
        var said = r.wanted_names[q] + ": " + why
        if status == "no":
            r.problem_with(ERROR_GRADIENT, where, said^, served^)
        elif status == "unknown":
            r.unknown("gradients", where, said^)
    return rows


def _argument(r: ProgramValidation, p: OpsProgram, reference: Int) -> String:
    """The name of the argument that recorded reference `reference` is of its operation."""
    var node = r.reader[reference]
    var operand = reference - p.a_at[node]
    if r.function_of[node] < 0:
        return op_operand_name(p, node, operand)
    ref f = r.functions[r.function_of[node]]
    var k = f.refused_argument(operand)
    if k < 0:
        return String("operand ") + String(operand)
    return f.names[k].copy()


def _served(r: ProgramValidation, p: OpsProgram, node: Int) -> List[String]:
    """The arguments of operation `node` that a gradient does reach, by name."""
    var names = List[String]()
    if r.function_of[node] >= 0:
        ref f = r.functions[r.function_of[node]]
        for k in range(len(f.names)):  # small-loop(one function's arguments)
            if f.gives[k] > 0:
                names.append(f.names[k].copy())
        return names^
    for j in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
        if r.edges[j] == GRAD_FLOWS:
            names.append(op_operand_name(p, node, j - p.a_at[node]))
    return names^


def _refusal(r: ProgramValidation, p: OpsProgram, reference: Int) -> String:
    """Why the gradient ends at `reference`: the operation's refusal; for a function, the text a backward through it raises
    (autograd/ops_api.mojo `_function_refuse`), without the class word."""
    var node = r.reader[reference]
    if r.function_of[node] < 0:
        return op_refusal(p, node, reference - p.a_at[node])
    ref f = r.functions[r.function_of[node]]
    var k = f.refused_argument(reference - p.a_at[node])
    var raised = fn_refusal_text(f.path) + f.words
    if k >= 0 and f.whys[k].byte_length() > 0:
        raised = fn_guard_text(f.path, f.whys[k])
    if raised.startswith("ValueError: "):
        return String(raised[byte=12:])
    return raised^


def _unsure(r: ProgramValidation, p: OpsProgram, reference: Int) -> String:
    var node = r.reader[reference]
    if p.code[node] == _FUNCTION_OUTPUT:
        return String("the function's derivative rule for this output is bound when the call has answered")
    if r.function_of[node] < 0:
        if op_gradient(p, node, reference - p.a_at[node]) != GRAD_UNKNOWN:  # (so `read_edges` said it: `inside`)
            return String("the program this operation runs holds a function or a random draw, which carries no gradient there: a "
                          + "backward is refused if its input depends on this argument")
        return String("what a backward does with this argument is not stated for the operation")
    ref f = r.functions[r.function_of[node]]
    if f.error.byte_length() > 0:
        return String("the call itself is refused: ") + f.error
    if f.member:
        return String("an estimator's derivative depends on what it was fitted on, which its call decides")
    return String("the function has a derivative rule; whether it serves this argument is decided when the call has answered") + f.words


def check_host_crossings(p: OpsProgram, mut r: ProgramValidation, mut doc: JsonDoc) -> Int:
    """host_crossings: the operations that would read a GPU's words back, or run on the host, in a run on a GPU. Empty for a
    run on the CPU, whose memory is the host's. The inputs' upload and the outputs' way home are every run's."""
    var rows = json_add_array(doc)
    if not r.gpu:
        return rows
    for v in range(r.walk.count()):  # driver-loop: over the operations
        var kind: StaticString = ""
        var why = op_reads_back(r.walk.programs[r.walk.holder[v]], r.walk.at[v])
        var arrays = List[String]()
        if why.byte_length() > 0:
            kind = "check"
        elif r.function_of[v] >= 0:
            var f = r.functions[r.function_of[v]].copy()
            if f.error.byte_length() > 0:
                continue
            if f.member:
                r.unknown("host_crossings", v, String("where an estimator reads its arrays is its state's answer, given when it runs"))
            elif f.asks_cpu:
                kind = "call"
                why = String("the call asks for device='cpu'")
            elif not r.here:
                r.unknown("host_crossings", v, String("where ") + f.path + " runs is the GPU library's answer: validate the program in "
                          + "a session of that device")
            elif not f.kernel:
                kind = "call"
                why = String("this library has no GPU kernel of ") + f.path + ": the CPU library beside it runs the call"
            elif len(f.host_arrays) > 0:
                kind = "arrays"
                why = String("the function reads these arrays in host memory")
                arrays = f.host_arrays.copy()
            else:
                r.unknown("host_crossings", v, String("whether a part of ") + f.path + " itself runs on the CPU is said by its call "
                          + "(Session.function_report)")
        if kind.byte_length() == 0:
            continue
        var row = json_add_object(doc)
        _at_visit(r, doc, row, v)
        json_put(doc, row, "kind", json_add_string(doc, String(kind)))
        if len(arrays) > 0:
            var names = json_add_array(doc)
            for k in range(len(arrays)):  # small-loop(one function's array arguments)
                json_push(doc, names, json_add_string(doc, arrays[k]))
            json_put(doc, row, "arrays", names)
        json_put(doc, row, "why", json_add_string(doc, why))
        json_push(doc, rows, row)
    return rows


def check_guarantees(p: OpsProgram, mut r: ProgramValidation, mut doc: JsonDoc) -> Int:
    """guarantees: whether the same inputs give the same bits on every vendor's GPU and on the CPU, and what breaks it. A
    session of a fast library runs its operations with that library's kernels, whatever mode is asked about."""
    var row = json_add_object(doc)
    var broken = json_add_array(doc)
    var kept = r.identical and MEMBER_ROUTE_MODE == 1
    for q in range(len(r.functions)):  # driver-loop: over the program's functions
        if r.functions[q].process_state:
            kept = False
            var one = json_add_object(doc)
            _at_visit(r, doc, one, r.functions[q].visit)
            json_put(doc, one, "why", json_add_string(doc, "it reads or writes the process's own state, so two equal calls may "
                                                           + "answer differently"))
            json_push(doc, broken, one)
    json_put(doc, row, "identical", json_add_bool(doc, kept))
    json_put(doc, row, "broken_by", broken)
    if not r.identical:
        json_put(doc, row, "why", json_add_string(doc, "mode 'fast' promises no bits: every operation of the program may answer "
                                                       + "other last places on another device"))
    elif MEMBER_ROUTE_MODE != 1:
        json_put(doc, row, "why", json_add_string(doc, "this session belongs to the fast library, whose kernels promise no "
                                                       + "bits: capture the program in a session of the identical one"))
    return row


def check_unverified(p: OpsProgram, mut r: ProgramValidation, mut doc: JsonDoc) -> Int:
    """unverified: the program's operations no verify test covers, as the catalog's data says; "unknown" where it says
    nothing of any of them."""
    var catalog = -1
    try:
        catalog = verify_c_function_find("catalog.describe")
    except error:
        r.unknown("unverified", -1, String("this library has no catalog to ask: ") + String(error))
        return json_add_string(doc, "unknown")
    var rows = json_add_array(doc)
    var answered = 0
    var asked = Dict[String, Int]()
    var session = SessionTests()
    for v in range(r.walk.count()):  # driver-loop: over the operations: each name asked once
        var path = r.name_of(v)
        var own = op_family(r.walk.code(v)) != OPF_FUNCTION
        if own:
            path = String("Session.") + path
        elif r.walk.code(v) != _FUNCTION:
            continue  # (one more output of a function already asked)
        if path in asked:
            continue
        asked[path] = v
        var why = String("")
        var tests = session.of(catalog, r.walk.code(v), why) if own else _verify_tests(catalog, path, why)
        if tests < 0:
            r.unknown("unverified", v, path + ": " + why)
            continue
        answered += 1
        if tests == 0:
            json_push(doc, rows, json_add_string(doc, path))
    if answered == 0 and len(asked) > 0:
        return json_add_string(doc, "unknown")
    return rows


def _described(catalog: Int, path: String, mut entry: JsonDoc) raises -> Int:
    """The catalog's entry of `path`, read into `entry`: its root. Raises the catalog's own refusal."""
    var keys: List[String] = [String("path")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path.copy()))
    var scalars = List[Float64](length=1, fill=0.0)
    var handle = verify_c_function_call(catalog, keys, values, List[String](), List[Int](), List[Int64](), List[Int](),
                                        List[Int64](), Int(scalars.unsafe_ptr()), 0)
    _ = len(scalars)  # written through its address during the call
    var raw = List[UInt8]()
    try:
        var kept = result_at(handle)
        if len(kept[].arrays) > 0:
            for b in range(len(kept[].arrays[0].data)):  # small-loop(one catalog entry's bytes)
                if kept[].arrays[0].data[b] == UInt8(0):
                    break
                raw.append(kept[].arrays[0].data[b])
    finally:
        verify_c_result_free(handle)
    return json_parse(entry, raw)


def _verify_tests(catalog: Int, path: String, mut why: String) -> Int:
    """How many verify tests the catalog counts for `path`; -1 when it does not say, and `why`: the catalog's own refusal (it
    has no such entry, or its data is not there)."""
    why = String("the catalog's entry counts no verify tests")
    try:
        var entry = JsonDoc()
        var root = _described(catalog, path, entry)
        var count = json_member(entry, json_member(entry, root, "verify"), "count")
        if json_kind(entry, count) == JSON_NUMBER:
            return json_number_int(entry, count)
    except error:
        why = String(error)
    return -1


struct SessionTests(Movable):
    """How many verify tests call each of the session's own operations, by the operation's number: the methods of the catalog's entry of
    the session, whose rows say both ("codes", "tests"). The entry is read once, when the first operation asks."""
    var asked: Bool
    var codes: List[Int]
    var tests: List[Int]
    var why: String

    def __init__(out self):
        self.asked = False
        self.codes = List[Int]()
        self.tests = List[Int]()
        self.why = String("the catalog's entry of the session says nothing of this operation's tests")

    def of(mut self, catalog: Int, code: Int, mut why: String) -> Int:
        """The count for operation `code`; -1 when the catalog does not say, and why."""
        if not self.asked:
            self.asked = True
            try:
                self._read(catalog)
            except error:
                self.why = String(error)
        var found = -1
        for k in range(len(self.codes)):  # small-loop(the session's operations)
            if self.codes[k] == code:
                found = max(found, 0) + self.tests[k]
        if found < 0:
            why = self.why.copy()
        return found

    def _read(mut self, catalog: Int) raises:
        var entry = JsonDoc()
        var root = _described(catalog, String("ops.Session"), entry)
        var methods = json_member(entry, root, "methods")
        for m in range(json_count(entry, methods)):  # small-loop(the session's operations)
            var row = json_item(entry, methods, m)
            var codes = json_member(entry, row, "codes")
            var tests = json_member(entry, row, "tests")
            if json_kind(entry, tests) != JSON_NUMBER:
                continue
            for k in range(json_count(entry, codes)):  # small-loop(one or two numbers)
                self.codes.append(json_number_int(entry, json_item(entry, codes, k)))
                self.tests.append(json_number_int(entry, tests))


def read_shapes(p: OpsProgram, mut r: ProgramValidation):
    """The shapes `ProgramValidation.read_values` left unknown, first to last operation, by what vmap reads of an operation."""
    for node in range(p.n_nodes()):  # driver-loop: over the operations
        var v = p.n_in + node
        if r.known[v]:
            continue
        r._shape(p, node)  # (again: an operand's shape may be known since)
        if r.known[v]:
            continue
        var found = False
        var shape = _shape_if_said(p, node, r.shapes, r.known, r.values, found)
        if found:
            r.shapes[v] = shape
            r.known[v] = True


def _trained(p: OpsProgram, r: ProgramValidation) -> List[Bool]:
    """By parameter: its gradient is asked."""
    var trainable = List[Bool](length=len(p.params), fill=False)
    for q in range(len(r.wanted)):  # driver-loop: over the gradients asked
        if r.wanted[q] >= r.values:
            trainable[r.wanted[q] - r.values] = True
    return trainable^


def check_peak_memory(p: OpsProgram, mut r: ProgramValidation, mut doc: JsonDoc, device_bytes: Int) -> Int:
    """peak_memory: the most a run, or with `training` a step, holds at one time (autograd/program_memory.mojo); a problem where
    the device's memory, `device_bytes` (0: it does not say, or another device is asked about), is less. The last check: it
    reads shapes that the others leave unknown.

    WHAT IS A LIMIT. An NVIDIA or AMD device holds no more than its own memory. An Apple GPU shares the machine's,
    which the machine pages, so whatever figure it names is no limit of its own: there the figures are stated,
    `device_bytes` among them, and nothing is refused by them (lane w1383)."""
    read_shapes(p, r)
    var peak = step_peak(p, r.shapes, r.known, _trained(p, r)) if r.training else run_peak(p, r.shapes, r.known)
    if not peak.known:
        for node in range(p.n_nodes()):  # driver-loop: over the operations
            if not r.known[p.n_in + node]:
                r.unknown("peak_memory", node, String("the shape of this value is the call's answer; Program.profile measures a run"))
                break
        return json_add_string(doc, "unknown")
    var at = peak.largest - p.n_in
    var named = String("input") + String(peak.largest)
    if at >= 0:
        named = String("that of operation ") + String(at) + ", " + r.name_of(at)
    var refusal = peak_refusal(peak, 0 if TARGET_HAS_APPLE_GPU else device_bytes, named, r.training)
    if refusal.byte_length() > 0:
        var other: List[String] = [String("cpu")]
        r.problem_with(ERROR_MEMORY, max(at, -1), refusal^, other^)
    var report = json_add_object(doc)
    json_put(doc, report, "bytes", json_add_int(doc, peak.total()))
    json_put(doc, report, "value_bytes", json_add_int(doc, peak.values))
    json_put(doc, report, "gradient_bytes", json_add_int(doc, peak.gradients))
    json_put(doc, report, "parameter_bytes", json_add_int(doc, peak.parameters))
    json_put(doc, report, "node", json_add_int(doc, peak.node))
    json_put(doc, report, "largest_node", json_add_int(doc, max(at, -1)))
    json_put(doc, report, "largest_bytes", json_add_int(doc, peak.largest_bytes))
    json_put(doc, report, "device_bytes", json_add_int(doc, device_bytes))
    return report


# ---- fusion: each graph pass run alone on the captured description


def _nodes(mut doc: JsonDoc, listed: List[Int]) -> Int:
    var rows = json_add_array(doc)
    for k in range(len(listed)):  # driver-loop: over the operations listed
        json_push(doc, rows, json_add_int(doc, listed[k]))
    return rows


struct PassUse(Movable):
    """WHERE EACH GRAPH PASS REWRITES THIS PROGRAM, asked of the three descriptions a program is run by, each made as its run
    makes it: run(optimize=True)'s, the default run's and, with `training`, a fit's step's. No switch is named here but the
    one that says whether a fit reads its description at all (autograd/program_kept.mojo `keep_training`), so a pass whose
    default changes, and a pass that is new, is reported as it is."""
    var optimized: ProgramOptimization
    var by_default: ProgramOptimization
    var run_rewritten: Bool
    var stepped: ProgramOptimization
    var training: Bool
    #: the passes that have their row
    var told: List[String]

    def __init__(out self, p: OpsProgram, trainable: List[Bool], run_rewritten: Bool, training: Bool):
        self.optimized = program_optimize(p, True)
        self.by_default = _default_passes(p, List[Bool]())
        self.run_rewritten = run_rewritten
        if training:
            self.stepped = _default_passes(p, trainable)
        else:
            self.stepped = ProgramOptimization(p)
        self.training = training
        self.told = List[String]()
        # (what the last pass of a run drops is what the others left without a reader: no rewrite of its own)
        self.told.append(String("dead_intermediates"))

    def row(mut self, mut doc: JsonDoc, rows: Int, name: String, nodes: Int) -> Int:
        """The row of pass `name`; `nodes`: the JSON value of the operations it would rewrite."""
        var row = json_add_object(doc)
        json_put(doc, row, "pass", json_add_string(doc, name))
        json_put(doc, row, "nodes", nodes)
        json_put(doc, row, "on_with_optimize", json_add_bool(doc, _rewrites(self.optimized, name)))
        json_put(doc, row, "on_by_default", json_add_bool(doc, self.run_rewritten and _rewrites(self.by_default, name)))
        if self.training:
            var kept = GRAPH_STEP_DESCRIPTION and (GRAPH_DEFAULT_PASSES or GRAPH_DUPLICATES)
            json_put(doc, row, "on_in_fit", json_add_bool(doc, kept and _rewrites(self.stepped, name)))
        json_push(doc, rows, row)
        self.told.append(name.copy())
        return row

    def untold(self, plan: ProgramOptimization) -> List[String]:
        """The passes that rewrote something in `plan` and have no row."""
        var names = List[String]()
        for i in range(len(plan.pass_names)):  # small-loop(the passes: a handful)
            if plan.rewrites[i] > 0 and plan.pass_names[i] not in self.told and plan.pass_names[i] not in names:
                names.append(plan.pass_names[i].copy())
        return names^


def _rewrites(plan: ProgramOptimization, name: String) -> Bool:
    """Whether pass `name` ran in `plan` and rewrote something."""
    for i in range(len(plan.pass_names)):  # small-loop(the passes: a handful)
        if plan.pass_names[i] == name and plan.rewrites[i] > 0:
            return True
    return False


def _pass_name(plan: ProgramOptimization) -> String:
    """The name the last pass run on `plan` gave itself."""
    return plan.pass_names[len(plan.pass_names) - 1].copy()


def _node_args(p: OpsProgram, node: Int) -> List[Int]:
    var args = List[Int]()
    for j in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
        args.append(p.args[j])
    return args^


def check_fusion(p: OpsProgram, mut r: ProgramValidation, mut doc: JsonDoc) -> Int:
    """fusion: which operations each graph pass would rewrite, by the pass's name, and which of the program's runs it
    rewrites in this build (`PassUse`). With `training` the passes keep off every value a gradient flows through, as a
    fit's step does."""
    var n = p.n_nodes()
    var rows = json_add_array(doc)
    var trainable = List[Bool]()
    if r.training:
        trainable = _trained(p, r)
    var use = PassUse(p, trainable, r.run_rewritten, r.training)
    for which in range(2):  # small-loop(the two rewrites of views: reshapes, then axis orders)
        var plan = ProgramOptimization(p)
        var removable = List[Bool](length=n, fill=False)
        _views(plan, removable, which == 0, trainable)
        var listed = List[Int]()
        for k in range(n):  # driver-loop: over the operations: a rewritten one, or one it was read through
            if removable[k] or not _same_node(p, k, plan.program, k, _node_args(p, k)):
                listed.append(k)
        _ = use.row(doc, rows, _pass_name(plan), _nodes(doc, listed))
    var hoisted = ProgramOptimization(p)
    _hoist_word_maps(hoisted, trainable)
    var moved = List[Int]()
    for k in range(len(hoisted.source_nodes)):  # driver-loop: over the operations, in the order the pass leaves
        if hoisted.source_nodes[k] != k:
            moved.append(hoisted.source_nodes[k])
    _ = use.row(doc, rows, _pass_name(hoisted), _nodes(doc, moved))
    var once = ProgramOptimization(p)
    _duplicates(once, trainable)
    var stays = _kept_nodes(once, n)
    var repeats = List[Int]()
    for k in range(n):  # driver-loop: over the operations: the ones an earlier equal one stands for
        if not stays[k]:
            repeats.append(k)
    _ = use.row(doc, rows, _pass_name(once), _nodes(doc, repeats))
    var chained = ProgramOptimization(p)
    _fuse_chains(chained, trainable)
    var left = _kept_nodes(chained, n)
    var steps = List[Int]()
    var chains = json_add_array(doc)
    for k in range(chained.program.n_nodes()):  # driver-loop: over the operations the pass leaves
        if chained.program.code[k] != OPC_CHAIN:
            continue
        # the chain ends at its source operation; the step before each step is the one operand that went
        var members = List[Int]()
        var at = chained.source_nodes[k]
        while at >= 0:  # driver-loop: over one chain's steps, last to first (each reads values before it, so it ends)
            members.append(at)
            var before = -1
            for j in range(p.a_at[at], p.a_at[at + 1]):  # small-loop(a step's one or two operands)
                var maker = p.args[j] - p.n_in
                if maker >= 0 and not left[maker]:
                    before = maker
            at = before
        members.reverse()
        for i in range(len(members)):  # small-loop(a chain's steps)
            steps.append(members[i])
        json_push(doc, chains, _nodes(doc, members))
    var row = use.row(doc, rows, _pass_name(chained), _nodes(doc, steps))
    json_put(doc, row, "chains", chains)
    # a pass of a run that has no row above: said by its name, and that its operations are not listed
    var others = use.untold(use.optimized)
    others.extend(use.untold(use.by_default))
    others.extend(use.untold(use.stepped))
    for i in range(len(others)):  # small-loop(the passes: a handful)
        if others[i] in use.told:
            continue
        _ = use.row(doc, rows, others[i], json_add_string(doc, "unknown"))
        r.unknown("fusion", -1, String("which operations the pass ") + others[i] + " rewrites: it runs after other passes alone")
    return rows


def _kept_nodes(plan: ProgramOptimization, n: Int) -> List[Bool]:
    """By operation of the captured program: whether the pass left it."""
    var kept = List[Bool](length=n, fill=False)
    for k in range(len(plan.source_nodes)):  # driver-loop: over the operations the pass leaves
        kept[plan.source_nodes[k]] = True
    return kept^


# ---------------------------------------------------------------- the report


def _problem_rows(r: ProgramValidation, mut doc: JsonDoc) -> Int:
    var rows = json_add_array(doc)
    for q in range(len(r.problem_error)):  # driver-loop: over the report's problems
        var row = json_add_object(doc)
        json_put(doc, row, "error", json_add_string(doc, r.problem_error[q]))
        _at_visit(r, doc, row, r.problem_visit[q])
        json_put(doc, row, "message", json_add_string(doc, r.problem_text[q]))
        var listed = json_add_array(doc)
        for k in range(len(r.problem_alternatives[q])):  # small-loop(one problem's alternatives)
            json_push(doc, listed, json_add_string(doc, r.problem_alternatives[q][k]))
        json_put(doc, row, "alternatives", listed)
        json_push(doc, rows, row)
    return rows


def _unknown_rows(r: ProgramValidation, mut doc: JsonDoc) -> Int:
    var rows = json_add_array(doc)
    for q in range(len(r.unknown_check)):  # driver-loop: over what the report does not know
        var row = json_add_object(doc)
        json_put(doc, row, "check", json_add_string(doc, r.unknown_check[q]))
        _at_visit(r, doc, row, r.unknown_visit[q])
        json_put(doc, row, "why", json_add_string(doc, r.unknown_text[q]))
        json_push(doc, rows, row)
    return rows


def program_validate_json[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, input_names: List[String], device: String, mode: String, training: Bool, wrt: SchemaValue,
) raises -> String:
    """Program.validate(*, device=None, mode=None, training=False, wrt=None) of program `pid`, as JSON text.
    `input_names`: an imported model's declared input names (empty: input0, input1, ...); `device`, `mode`: the words
    given, "None" for the library's own; `wrt`: the names whose gradient is asked."""
    var pi = s._program_index(pid)
    var p = s.programs[pi].copy()  # (every check reads this one copy: the session makes plans while the report is made)
    var r = ProgramValidation(p)
    read_parameters(s, p, r)
    r.ask(p, input_names, device, mode, training, wrt)
    r.read_values(p)
    read_functions(s, p, r)
    read_default_run(s, pi, r)
    if len(r.wanted) > 0:
        r.read_edges(p)
        r.read_backward(p)
    var doc = JsonDoc()
    var report = json_add_object(doc)
    # THE TABLE: a check is a line here, (its name in the report, its function over the program and the facts)
    json_put(doc, report, "valid", check_admission(p, r, doc))
    json_put(doc, report, "device", json_add_string(doc, "gpu" if r.gpu else "cpu"))
    json_put(doc, report, "mode", json_add_string(doc, "identical" if r.identical else "fast"))
    json_put(doc, report, "gradients", check_gradients(p, r, doc))
    json_put(doc, report, "host_crossings", check_host_crossings(p, r, doc))
    json_put(doc, report, "fusion", check_fusion(p, r, doc))
    json_put(doc, report, "guarantees", check_guarantees(p, r, doc))
    json_put(doc, report, "unverified", check_unverified(p, r, doc))
    var device_bytes = 0
    comptime if E.IS_DEVICE:
        if r.gpu:
            device_bytes = Int(sequence_ctx().get_memory_info()[1])
    json_put(doc, report, "peak_memory", check_peak_memory(p, r, doc, device_bytes))
    # what the checks found: a name already in the report keeps its place and takes the new value
    json_put(doc, report, "valid", json_add_bool(doc, len(r.problem_error) == 0))
    json_put(doc, report, "problems", _problem_rows(r, doc))
    json_put(doc, report, "unknown", _unknown_rows(r, doc))
    return _json_text(doc, report)
