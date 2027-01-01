# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW MANY VALUES A SAVED PROGRAM ANSWERS, for a derivative rule whose node holds that number in no shape: the rows of a Jacobian it asks
for. Out of optimize/rules_solvers.mojo (`_answers`, the body unchanged) when the sensitivity family's rules (sensitivity/rules_identify.mojo)
became the second to ask it.

CARE: one read of the record, once per binding of a rule. A leaf. State: none. Unsafe memory operations: none."""
from autograd.program import OpsProgram, program_from_words
from autograd.program_table import program_record_start, program_record_tail
from core.json_schema_value import json_schema_value
from core.native_json_value import JSON_STRING, JsonDoc, json_count, json_item, json_kind, json_parse, json_string
from training.checkpoint import CKPT_SECTION_PROGRAM, read_checkpoint_unchecked


def program_answers(given: String) raises -> Int:
    """How many values the program `given` (the JSON of a path or of a program's three lists, as optimize/rule_arguments.mojo
    `rule_program_of` answers it) answers, -1 when the file it names holds no program."""
    var doc = JsonDoc()
    var at = json_parse(doc, List[UInt8](given.as_bytes()))
    var program: OpsProgram
    if json_kind(doc, at) == JSON_STRING:
        var path = json_string(doc, at)
        var ck = read_checkpoint_unchecked(path)
        if ck.section_kind != CKPT_SECTION_PROGRAM:
            return -1
        var what = String("'") + path + "'"
        var start = program_record_start(ck.ext_ints, what)
        program = program_from_words(program_record_tail(ck.ext_ints, start), ck.ext_floats, what)
    else:
        var ints = List[Int64]()
        var words = json_item(doc, at, 0)
        for k in range(json_count(doc, words)):  # driver-loop: over a small program's words, once per binding
            ints.append(json_schema_value(doc, json_item(doc, words, k), String("Session.function"),
                                          String("program")).integer)
        var floats = List[Float32]()
        words = json_item(doc, at, 1)
        for k in range(json_count(doc, words)):  # small-loop(the program's float arguments)
            floats.append(Float32(json_schema_value(doc, json_item(doc, words, k), String("Session.function"),
                                                    String("program")).number))
        program = program_from_words(ints, floats, String("the program given"))
    var count = 0
    for k in range(len(program.out_shapes)):  # small-loop(a program's outputs)
        count += program.out_shapes[k].count()
    return count
