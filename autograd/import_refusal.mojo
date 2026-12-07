# SPDX-License-Identifier: Apache-2.0
"""THE ONNX IMPORT'S REFUSAL WORDS IN CORE (lane nn2b2, 2026-12-07): the door's `_status` and `_unsupported`
(bindings/autograd_import_metadata_pyapi_door.mojo:220-269) over an `OnnxImport` result, ONE body for every C path
that imports a model: `import_model` (autograd/session_member.mojo `session_member_import`), `importers.onnx.read`'s
file refusals (`session_member_graph_new`) and `models.verify_catalog_entry` (transformer/hf_catalog_verify.mojo, whose
`_import_refusal` held this body until lane nn2b2 moved it here unchanged).

Python raises importers.UnsupportedModel, a ValueError, for the problems: the text here begins "ValueError:" (ABI 11:
the class word) and an adapter raises its own UnsupportedModel class for a "cannot be imported" text. Once per import.
"""
from autograd.import_lower import OnnxImport, IMPORT_OK, IMPORT_BAD_VALUE, IMPORT_PROBLEMS, IMPORT_READ_FAILED


def import_refusal(r: OnnxImport, source: String) raises:
    """Nothing for IMPORT_OK; else the door's words for the result's status."""
    if r.status == IMPORT_OK:
        return
    if r.status == IMPORT_PROBLEMS:
        var all_nodes = True
        for i in range(len(r.problems)):  # small-loop(the lowerer's refusal records)
            all_nodes = all_nodes and r.problems[i].has_op
        var noun = String("node") if all_nodes else String("item")
        if len(r.problems) != 1:
            noun += "s"
        var base = source
        var b = source.as_bytes()
        for i in range(len(b)):  # small-loop(the bytes of one path)
            if b[i] == 47:
                base = String(source[byte = i + 1 :])
        if base.byte_length() == 0:
            base = source
        var message = "ValueError: " + String(len(r.problems)) + " " + noun + " of " + base + " cannot be imported:"
        for i in range(len(r.problems)):  # small-loop(the lowerer's refusal records)
            message += "\n  " + r.problems[i].name
            if r.problems[i].has_op:
                message += " (" + r.problems[i].op + ")"
            message += ": " + r.problems[i].why
        raise Error(message)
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
