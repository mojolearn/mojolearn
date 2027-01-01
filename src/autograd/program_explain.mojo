# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Program.inspect(explain=True): ONE EXPLANATION OF A PROGRAM, OPERATION BY OPERATION, WITHOUT A RUN (lane w1353): where it runs, the
shape, type and bytes of its value, what it reads back, which graph pass rewrites it, and what its call did in the program's last run.

NOTHING IS WORKED OUT HERE THAT ANOTHER REPORT ALREADY ANSWERS: each fact is asked of what answers it there.
  the operations, their names and families   autograd/program_walk.mojo, as Program.inspect's rows
  what comes back to the host, and why       Program.validate's `check_host_crossings`, so the two reports agree
  which pass rewrites which operations       Program.validate's `check_fusion`
  a value's shape                            the program's own words: validate's reading, then vmap's (`_shape_if_said`)
  the most its values hold at one time       autograd/program_memory.mojo, from the placement a run is made with
  what a function's call did                 the records Session.function_report lists (`OpsSession.function_records`)

THE REPORT, a JSON object:
  device, mode   of the session
  nodes          [{node, op, family, inputs: ["input0", "node3", "parameter1"], runs: "gpu" | "cpu", shape, dtype, bytes, crossing: null |
                 {kind, why, arrays}, rewritten_by: [passes that rewrite it in an ordinary run], last_run: null | {ran, copies, uploads,
                 downloads}}]; shape and bytes are null where only the call says them
  totals         {operations, on_gpu, on_cpu, host_crossings, input_bytes, output_bytes, parameter_bytes, peak_value_bytes}: the last the
                 most bytes the program's values hold at one time as captured, a kernel's own working memory not counted; null where a
                 shape is not known
  passes         validate's `fusion`
  unknown        [{check, node, op, why}]

A program that vmap made is explained like any other: its rows are the mapped operations.

COST: its own call; inspect without explain, a run and a validate do nothing more than before. Host work over the program's words, once a
call; serial by nature: each shape follows from the ones before it. State: none. Nothing that runs a program imports this file."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
from core.native_json_value import (
    JsonDoc, JSON_STRING, json_add_int, json_add_null, json_add_string, json_add_array, json_add_object, json_count, json_item,
    json_kind, json_member, json_number_equals, json_push, json_put, json_string_is, json_truthy,
)
from sequence.exec_trait import Exec
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram
from autograd.program_memory import run_peak
from autograd.program_optimize import program_optimize
from autograd.program_validate import (
    ProgramValidation, _unknown_rows, check_fusion, check_host_crossings, read_default_run, read_functions, read_parameters,
    read_shapes,
)
from autograd.program_walk import json_shape
from autograd.session_parts import _json_text


def _value_name(p: OpsProgram, reference: Int) -> String:
    """A value as the report calls it."""
    if reference < 0:
        return String("parameter") + String(-reference - 1)
    if reference < p.n_in:
        return String("input") + String(reference)
    return String("node") + String(reference - p.n_in)


def _bytes_of(r: ProgramValidation, place: Int) -> Int:
    """A value's bytes: float32 or int32 words, both of four."""
    return 4 * r.shapes[place].count()


def _listed_row(doc: JsonDoc, rows: Int, node: Int) -> Int:
    """The row about operation `node`, -1 for none."""
    for k in range(json_count(doc, rows)):  # driver-loop: over a report's rows
        var row = json_item(doc, rows, k)
        if json_number_equals(doc, json_member(doc, row, "node"), node):
            return row
    return -1


def _rewritten_by(mut doc: JsonDoc, passes: Int, node: Int) -> Int:
    """The passes that rewrite operation `node` in an ordinary run, by name."""
    var names = json_add_array(doc)
    for k in range(json_count(doc, passes)):  # small-loop(the passes: a handful)
        var row = json_item(doc, passes, k)
        var nodes = json_member(doc, row, "nodes")
        if json_kind(doc, nodes) == JSON_STRING or not json_truthy(doc, json_member(doc, row, "on_by_default")):
            continue
        for q in range(json_count(doc, nodes)):  # driver-loop: over the operations one pass rewrites
            if json_number_equals(doc, json_item(doc, nodes, q), node):
                json_push(doc, names, json_member(doc, row, "pass"))
                break
    return names


def _last_calls[E: Exec & Movable & Deinitable](mut s: OpsSession[E], r: ProgramValidation) -> List[Int]:
    """By operation, the record of its function's last call, -1 for none: the session's last records, when they are the calls of this
    program's functions in their order: its last run's, or, before one, the calls it was captured from. (Another program or another
    call may have run since: then none.)"""
    var own = List[Int]()
    for v in range(r.walk.own()):  # driver-loop: over the operations
        if r.function_of[v] >= 0:
            own.append(v)
    var calls = List[Int](length=r.walk.own(), fill=-1)
    var shown = s.function_records()
    var first = len(shown) - len(own)
    if first < 0:
        return calls^
    for k in range(len(own)):  # driver-loop: over the program's functions
        if s.fnn.records[shown[first + k]].name != r.functions[r.function_of[own[k]]].path:
            return calls^
    for k in range(len(own)):  # driver-loop: over the program's functions
        calls[own[k]] = shown[first + k]
    return calls^


def program_explain_json[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, input_names: List[String], optimize: Bool,
) raises -> String:
    """The explanation (module note) of program `pid`, as captured or, with `optimize`, as its graph passes leave it, as JSON text."""
    var pi = s._program_index(pid)
    var p = s.programs[pi].copy()
    if optimize:
        var rewritten = program_optimize(p, True)
        swap(p, rewritten.program)
    var r = ProgramValidation(p)
    read_parameters(s, p, r)
    r.ask(p, input_names, String("None"), String("None"), False, SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    r.read_values(p)
    read_functions(s, p, r)
    read_default_run(s, pi, r)
    read_shapes(p, r)
    var doc = JsonDoc()
    var report = json_add_object(doc)
    json_put(doc, report, "device", json_add_string(doc, "gpu" if r.gpu else "cpu"))
    json_put(doc, report, "mode", json_add_string(doc, "identical" if r.identical else "fast"))
    var crossings = check_host_crossings(p, r, doc)
    var passes = check_fusion(p, r, doc)
    var calls = _last_calls(s, r)
    var rows = json_add_array(doc)
    var on_cpu = 0
    for node in range(p.n_nodes()):  # driver-loop: over the operations
        var v = p.n_in + node
        var row = json_add_object(doc)
        json_put(doc, row, "node", json_add_int(doc, node))
        json_put(doc, row, "op", json_add_string(doc, r.name_of(node)))
        json_put(doc, row, "family", json_add_string(doc, r.walk.family[node]))
        var inputs = json_add_array(doc)
        for j in range(p.a_at[node], p.a_at[node + 1]):  # driver-loop: over operand references
            json_push(doc, inputs, json_add_string(doc, _value_name(p, p.args[j])))
        json_put(doc, row, "inputs", inputs)
        var crossing = _listed_row(doc, crossings, node)
        var cpu = not r.gpu or json_string_is(doc, json_member(doc, crossing, "kind"), "call")
        on_cpu += 1 if cpu else 0
        json_put(doc, row, "runs", json_add_string(doc, "cpu" if cpu else "gpu"))
        if r.known[v]:
            json_put(doc, row, "shape", json_shape(doc, r.shapes[v]))
        else:
            json_put(doc, row, "shape", json_add_null(doc))
            r.unknown("shape", node, String("the shape of this value is the call's answer"))
        json_put(doc, row, "dtype", json_add_string(doc, "I32" if r.ids[v] else "F32"))
        json_put(doc, row, "bytes", json_add_int(doc, _bytes_of(r, v)) if r.known[v] else json_add_null(doc))
        if crossing >= 0:
            var one = json_add_object(doc)
            json_put(doc, one, "kind", json_member(doc, crossing, "kind"))
            json_put(doc, one, "why", json_member(doc, crossing, "why"))
            var arrays = json_member(doc, crossing, "arrays")
            if arrays >= 0:
                json_put(doc, one, "arrays", arrays)
            json_put(doc, row, "crossing", one)
        else:
            json_put(doc, row, "crossing", json_add_null(doc))
        json_put(doc, row, "rewritten_by", _rewritten_by(doc, passes, node))
        if calls[node] >= 0:
            var ran = json_add_object(doc)
            json_put(doc, ran, "ran", json_add_string(doc, "gpu" if s.fnn.records[calls[node]].ran_gpu else "cpu"))
            json_put(doc, ran, "copies", json_add_int(doc, s.fnn.records[calls[node]].copies))
            json_put(doc, ran, "uploads", json_add_int(doc, s.fnn.records[calls[node]].uploads))
            json_put(doc, ran, "downloads", json_add_int(doc, s.fnn.records[calls[node]].downloads))
            json_put(doc, row, "last_run", ran)
        else:
            json_put(doc, row, "last_run", json_add_null(doc))
        json_push(doc, rows, row)
    json_put(doc, report, "nodes", rows)
    var totals = json_add_object(doc)
    json_put(doc, totals, "operations", json_add_int(doc, p.n_nodes()))
    json_put(doc, totals, "on_gpu", json_add_int(doc, p.n_nodes() - on_cpu))
    json_put(doc, totals, "on_cpu", json_add_int(doc, on_cpu))
    json_put(doc, totals, "host_crossings", json_add_int(doc, json_count(doc, crossings)))
    var moved = 0
    for k in range(p.n_in):  # driver-loop: over the program's inputs
        moved += _bytes_of(r, k)
    json_put(doc, totals, "input_bytes", json_add_int(doc, moved))
    moved = 0
    for k in range(len(p.out_shapes)):  # driver-loop: over the program's outputs
        moved += 4 * p.out_shapes[k].count()
    json_put(doc, totals, "output_bytes", json_add_int(doc, moved))
    moved = 0
    for k in range(len(p.params)):  # driver-loop: over the program's parameters
        moved += 4 * p.param_shapes[k].count()
    json_put(doc, totals, "parameter_bytes", json_add_int(doc, moved))
    var peak = run_peak(p, r.shapes, r.known)
    json_put(doc, totals, "peak_value_bytes", json_add_int(doc, peak.values) if peak.known else json_add_null(doc))
    json_put(doc, report, "totals", totals)
    json_put(doc, report, "passes", passes)
    json_put(doc, report, "unknown", _unknown_rows(r, doc))
    return _json_text(doc, report)
