# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE WALK OF A PROGRAM'S DESCRIPTION THAT ITS REPORTS READ (lane w1213, 2026-12-31): Program.inspect writes its rows
(`program_inspect_json`, moved unchanged out of autograd/session_program_member.mojo) and Program.validate decides its checks
(autograd/program_validate.mojo) from it. An operation is named, and its family told, here and nowhere else.

A VISIT is one operation of the program or of a program one of its operations holds: a scan's cell, a checkpointed segment,
a custom operation's forward (`ProgramWalk.nested`; validate asks for them, inspect does not). `node` is always the
operation of the program itself that the visit belongs to, so a report names a place its reader finds in inspect's rows.
The visits of the program's own operations come first, visit k its operation k.

Host work over a program's words, once a report. Serial by nature: each operation's facts are a few compares, and every
later one reads what the ones before it answer. State: none. Nothing that runs a program imports this file."""
from core.native_json_value import (
    JsonDoc, json_add_int, json_add_float, json_add_string, json_add_array, json_add_object, json_push, json_put,
)
from autograd.nn_cbw import cbw_from_words
from autograd.nn_ckpt import ckpt_decode
from autograd.nn_scan import scan_decode
from autograd.op_declared import op_family, op_family_name  # lane w1122: what an operation declares
from autograd.program import OpsProgram
from autograd.program_optimize import program_optimize
from autograd.program_tools import program_op_name
from autograd.rankn import ShapeN
from autograd.session_parts import _json_text

#: the operations that hold a program of their own (autograd/nn_scan.mojo OPS_SCAN, OPS_SCAN_CKPT; autograd/nn_ckpt.mojo
#: OPS_CHECKPOINT; autograd/nn_cbw.mojo OPS_CUSTOM_VJP)
comptime WALK_SCAN = 118
comptime WALK_CHECKPOINT = 119
comptime WALK_SCAN_CKPT = 120
comptime WALK_CUSTOM = 126


def walk_op_name(code: Int) -> String:
    """What a report calls operation `code`: autograd/program_tools.mojo `program_op_name`, and the names of the seven
    operations that file has none for (a report said "op_155"). They stand here because only a report reads them, and
    that file is compiled into every unit that holds a session. "op_<code>": no operation takes the code."""
    var name = program_op_name(code)
    if not name.startswith("op_"):
        return name^
    if code == 149:
        return String("max_pool indices")
    if code == 155:
        return String("interpolate")
    if code == 175 or code == 186:
        return String("cross_entropy")
    if code == 280:
        return String("lm_beam")
    if code == 281:
        return String("lm_beam_cache")
    if code == 282:
        return String("lm_ruled_pick")
    return name^


struct ProgramWalk(Movable):
    """The visits of one program (module note), in parallel lists."""
    #: the program, then the programs its operations hold, each with the operation of the program that holds it
    var programs: List[OpsProgram]
    var parents: List[Int]
    #: by visit: the operation of the program it belongs to; which of `programs` it stands in, and its place there; its
    #: name and its family's
    var node: List[Int]
    var holder: List[Int]
    var at: List[Int]
    var op: List[String]
    var family: List[String]
    #: by operation of the program whose own program could not be read: the operation, and why
    var damaged: List[Int]
    var damage: List[String]

    def __init__(out self, var p: OpsProgram):
        self.programs = List[OpsProgram]()
        self.parents = List[Int]()
        self.node = List[Int]()
        self.holder = List[Int]()
        self.at = List[Int]()
        self.op = List[String]()
        self.family = List[String]()
        self.damaged = List[Int]()
        self.damage = List[String]()
        self._enter(p^, -1)

    def _enter(mut self, var p: OpsProgram, parent: Int):
        """Every operation of `p` visited; `parent`: the operation of the program that holds it (-1: the program)."""
        var which = len(self.programs)
        for k in range(p.n_nodes()):  # driver-loop: over graph node metadata
            self.node.append(k if parent < 0 else parent)
            self.holder.append(which)
            self.at.append(k)
            self.op.append(walk_op_name(p.code[k]))
            self.family.append(op_family_name(op_family(p.code[k])))
        self.programs.append(p^)
        self.parents.append(parent)

    def nested(mut self):
        """The programs the operations hold, and what they hold, visited too. A list that grows as it is read: no
        operation's program can hold itself (each is words inside its holder's), so it ends."""
        var v = 0
        while v < len(self.node):  # driver-loop: over the visits, the ones this loop adds included
            var code = self.code(v)
            if code == WALK_SCAN or code == WALK_SCAN_CKPT or code == WALK_CHECKPOINT or code == WALK_CUSTOM:
                var parent = self.node[v]
                try:
                    var ints = self.ints_of(v)
                    var fs = self.floats_of(v)
                    if code == WALK_CUSTOM:
                        var custom = cbw_from_words(ints, fs)
                        self._enter(custom.forward.copy(), parent)
                    elif code == WALK_CHECKPOINT:
                        var segment = ckpt_decode(ints, fs)
                        self._enter(segment.program.copy(), parent)
                    else:
                        var scan = scan_decode(ints, fs)
                        self._enter(scan.cell.copy(), parent)
                except error:
                    self.damaged.append(parent)
                    self.damage.append(String(error))
            v += 1

    def count(self) -> Int:
        return len(self.node)

    def own(self) -> Int:
        """How many visits are the program's own operations."""
        return self.programs[0].n_nodes()

    def code(self, v: Int) -> Int:
        return self.programs[self.holder[v]].code[self.at[v]]

    def operands(self, v: Int) -> Int:
        """How many operands visit `v` was recorded with."""
        ref p = self.programs[self.holder[v]]
        return p.a_at[self.at[v] + 1] - p.a_at[self.at[v]]

    def ints_of(self, v: Int) -> List[Int]:
        """The recorded integers of visit `v`."""
        var words = List[Int]()
        var h = self.holder[v]
        for i in range(self.programs[h].i_at[self.at[v]], self.programs[h].i_at[self.at[v] + 1]):  # driver-loop: over integer attributes
            words.append(self.programs[h].ints[i])
        return words^

    def floats_of(self, v: Int) -> List[Float32]:
        """The recorded floats of visit `v`."""
        var words = List[Float32]()
        var h = self.holder[v]
        for i in range(self.programs[h].f_at[self.at[v]], self.programs[h].f_at[self.at[v] + 1]):  # driver-loop: over float attributes
            words.append(self.programs[h].fs[i])
        return words^


def json_shape(mut doc: JsonDoc, shape: ShapeN) -> Int:
    var d = json_add_array(doc)
    for j in range(shape.ndim):  # small-loop(a tensor's rank, at most 8)
        json_push(doc, d, json_add_int(doc, shape.d[j]))
    return d


def json_shapes(mut doc: JsonDoc, shapes: List[ShapeN]) -> Int:
    var listed = json_add_array(doc)
    for k in range(len(shapes)):  # small-loop(shapes: a program's inputs or outputs)
        json_push(doc, listed, json_shape(doc, shapes[k]))
    return listed


def program_inspect_json(captured: OpsProgram, optimize: Bool) raises -> String:
    """Program.inspect(*, optimize=False): the report of `captured`, after the graph passes with `optimize`, as JSON text
    (bindings/autograd_program_pyapi_door.mojo:434)."""
    var original_nodes = captured.n_nodes()
    var optimization = program_optimize(captured, optimize)
    # the description goes to the walk by a swap, not a copy: nothing below reads `optimization.program`
    var described = OpsProgram()
    swap(described, optimization.program)
    var walk = ProgramWalk(described^)
    ref p = walk.programs[0]
    var doc = JsonDoc()
    var report = json_add_object(doc)
    json_put(doc, report, "original_nodes", json_add_int(doc, original_nodes))
    json_put(doc, report, "nodes_removed", json_add_int(doc, original_nodes - p.n_nodes()))
    json_put(doc, report, "input_shapes", json_shapes(doc, p.in_shapes))
    json_put(doc, report, "output_shapes", json_shapes(doc, p.out_shapes))
    json_put(doc, report, "parameter_shapes", json_shapes(doc, p.param_shapes))
    json_put(doc, report, "optimization", json_add_string(doc, "structural_pass_pipeline" if optimize else "none"))
    var rows = json_add_array(doc)
    for k in range(p.n_nodes()):  # driver-loop: over graph node metadata
        var row = json_add_object(doc)
        json_put(doc, row, "node", json_add_int(doc, k))
        json_put(doc, row, "source_node", json_add_int(doc, optimization.source_nodes[k]))
        json_put(doc, row, "value", json_add_int(doc, p.n_in + k))
        json_put(doc, row, "op", json_add_string(doc, walk.op[k]))
        json_put(doc, row, "code", json_add_int(doc, p.code[k]))
        # lane w1122: the family that owns the operation, as the planner reads it (autograd/op_declared.mojo)
        json_put(doc, row, "family", json_add_string(doc, walk.family[k]))
        var args = json_add_array(doc)
        for j in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over input refs
            json_push(doc, args, json_add_int(doc, p.args[j]))
        var ints = json_add_array(doc)
        for j in range(p.i_at[k], p.i_at[k + 1]):  # driver-loop: over integer attributes
            json_push(doc, ints, json_add_int(doc, p.ints[j]))
        var floats = json_add_array(doc)
        for j in range(p.f_at[k], p.f_at[k + 1]):  # driver-loop: over float attributes
            json_push(doc, floats, json_add_float(doc, Float64(p.fs[j])))
        json_put(doc, row, "inputs", args)
        json_put(doc, row, "integers", ints)
        json_put(doc, row, "floats", floats)
        json_push(doc, rows, row)
    json_put(doc, report, "nodes", rows)
    var outputs = json_add_array(doc)
    for k in range(len(p.outs)):  # driver-loop: over output refs
        json_push(doc, outputs, json_add_int(doc, p.outs[k]))
    json_put(doc, report, "outputs", outputs)
    return _json_text(doc, report)
