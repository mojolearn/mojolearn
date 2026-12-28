# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONNX IMPORT'S REFUSAL WORDS IN CORE (lane nn2b2, 2026-12-07): the door's `_status` and `_unsupported`
(bindings/autograd_import_metadata_pyapi_door.mojo:220-269) over an `OnnxImport` result, ONE body for every C path
that imports a model: `import_model` (autograd/session_import_states.mojo `session_member_import`), `importers.onnx.read`'s
file refusals (`session_member_graph_new`) and `models.verify_catalog_entry` (autograd/hf_catalog_verify.mojo, whose
`_import_refusal` held this body until lane nn2b2 moved it here unchanged).

Python raises importers.UnsupportedModel, a ValueError, for the problems: the text here begins "UnsupportedModel:" (ABI 11:
the class word; lane core12, was "ValueError:" with each adapter testing the text) and an adapter raises its own
UnsupportedModel class by that word. Once per import.

THE SOURCE FIELD (lane gaps-core, 2026-12-09): the old importers.UnsupportedModel carried `.source`, the path (or
source name) the import was given, beside `.problems` (e8b04101e1^ bindings/autograd_import_metadata_pyapi_door.mojo
`_unsupported`: `fields[k_source] = source`). The problems refusal ends with the field line "@source: <source>"
(core/refusal_fields.mojo); every adapter's generic refusal reader sets it as the exception's `source`, and the message
before it is the old words unchanged.
"""
from autograd.import_lower import OnnxImport, IMPORT_OK, IMPORT_BAD_VALUE, IMPORT_PROBLEMS, IMPORT_READ_FAILED
from autograd.import_reader import onnx_info
from core.refusal_fields import refusal_field


def import_problems_text(names: List[String], ops: List[String], has_op: List[Bool], whys: List[String],
                         source: String) -> String:
    """The words of a refusal that lists problems, ONE body for the import (`import_refusal`) and the reader
    (`onnx_reader_refusal`): the old importers.UnsupportedModel's ("UnsupportedModel: <n> node(s)|item(s) of <basename>
    cannot be imported:", then per problem "  <name> (<op>): <why>", or "  <name>: <why>" for a value). The noun is
    "node" when every problem names an operation, else "item". Once per refusal."""
    var all_nodes = True
    for i in range(len(names)):  # small-loop(the refusal records)
        all_nodes = all_nodes and has_op[i]
    var noun = String("node") if all_nodes else String("item")
    if len(names) != 1:
        noun += "s"
    var base = source
    var b = source.as_bytes()
    for i in range(len(b)):  # small-loop(the bytes of one path)
        if b[i] == 47:
            base = String(source[byte = i + 1 :])
    if base.byte_length() == 0:
        base = source
    # lane core12 (core11 R1; py-thin R1): the class word is UnsupportedModel (capi/capi_error.mojo CAPI_CLASS_WORDS),
    # so every adapter raises its UnsupportedModel (a ValueError subclass in Python) by the word, never by testing the
    # message for "cannot be imported"; the message after the word is the old importers.UnsupportedModel's unchanged
    var message = "UnsupportedModel: " + String(len(names)) + " " + noun + " of " + base + " cannot be imported:"
    for i in range(len(names)):  # small-loop(the refusal records)
        message += "\n  " + names[i]
        if has_op[i]:
            message += " (" + ops[i] + ")"
        message += ": " + whys[i]
    return message^


def import_problem_fields(names: List[String], ops: List[String], has_op: List[Bool], whys: List[String]) -> String:
    """THE PROBLEMS AS FIELD LINES (lane core10, 2026-12-09; core-audit mechanism 2): one "\\n@problem: <name>\\t<op>\\t
    <why>" per refused construct in graph order (core/refusal_fields.mojo), <op> empty for a value, so every adapter's
    ONE generic refusal reader hands the exception its `problems` (Python `UnsupportedModel.problems`, as the old
    importers.UnsupportedModel held them: (name, op or None, why)) without parsing the message lines. The message lines
    stay (the old words, `str(e)`). Written before the "@source" field; once per refusal."""
    var fields = String("")
    for i in range(len(names)):  # small-loop(the refusal records)
        var op = String("")
        if has_op[i]:
            op = ops[i].copy()
        fields += refusal_field("problem", names[i] + "\t" + op + "\t" + whys[i])
    return fields^


def import_refusal(r: OnnxImport, source: String) raises:
    """Nothing for IMPORT_OK; else the door's words for the result's status."""
    if r.status == IMPORT_OK:
        return
    if r.status == IMPORT_PROBLEMS:
        var names = List[String]()
        var ops = List[String]()
        var has_op = List[Bool]()
        var whys = List[String]()
        for i in range(len(r.problems)):  # small-loop(the lowerer's refusal records)
            names.append(r.problems[i].name.copy())
            ops.append(r.problems[i].op.copy())
            has_op.append(r.problems[i].has_op)
            whys.append(r.problems[i].why.copy())
        raise Error(import_problems_text(names, ops, has_op, whys, source)
                    + import_problem_fields(names, ops, has_op, whys) + refusal_field("source", source))
    if r.status == IMPORT_BAD_VALUE:
        raise Error("ValueError: the model graph: " + r.message)
    if r.status == IMPORT_READ_FAILED:
        if r.read_status == 1:
            raise Error("ValueError: " + source + " is not an ONNX model: " + r.message)
        if r.read_status == 2:
            if r.missing:
                raise Error("FileNotFoundError: [Errno 2] No such file or directory: '" + source + "'")
            raise Error("OSError: " + source + ": " + r.message)
        raise Error("ValueError: " + source + ": " + r.message)
    raise Error("RuntimeError: the model import has another result layout")


def onnx_reader_refusal(h: Int, path: String) raises:
    """Nothing when the reader read the model of handle `h` (from `path`); else its refusal in the old door's words
    (`importers.onnx.read`, `session_member_graph_new`): statuses 1-4 as the import's read failures
    (`import_refusal`), status 5 the reader's problems as importers.UnsupportedModel (`import_problems_text`: the
    adapter raises its UnsupportedModel, a ValueError, with `.problems`, by the class word UnsupportedModel). Lane
    parity-tests (2026-12-09): status 5 said "<n> problems in <path>:", which no adapter recognised, so the read
    refusal lost the old UnsupportedModel and its `.problems` (test_import_onnx.py at e8b04101e1^); the reader's own
    native check (checks/native_tests/onnx_reader.mojo) compares this text with the old reader's. Once per read."""
    var info = onnx_info(h)
    var status = info.words[2] if len(info.words) > 2 else -1
    if status == 0:
        return
    if status >= 1 and status <= 4:
        var r = OnnxImport()
        r.status = IMPORT_READ_FAILED
        r.read_status = status
        r.message = info.strs[info.words[3]] if len(info.words) > 3 else String("")
        r.missing = len(info.words) > 4 and info.words[4] == 1
        import_refusal(r, path)
    if status == 5:
        var names = List[String]()
        var ops = List[String]()
        var has_op = List[Bool]()
        var whys = List[String]()
        var at = 4
        for _ in range(info.words[3]):  # small-loop(the reader's refusal records)
            names.append(info.strs[info.words[at]].copy())
            var op = info.words[at + 1]
            has_op.append(op >= 0)
            ops.append(info.strs[op].copy() if op >= 0 else String(""))
            whys.append(info.strs[info.words[at + 2]].copy())
            at += 3
        raise Error(import_problems_text(names, ops, has_op, whys, path)
                    + import_problem_fields(names, ops, has_op, whys) + refusal_field("source", path))
    raise Error("RuntimeError: the ONNX reader has another word layout")
