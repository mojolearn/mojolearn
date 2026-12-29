# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The text and file helpers of the verify commands, one body each (lane w1103): core/verify_profiles.mojo,
core/verify_documents.mojo, core/verify_conformance.mojo, core/verify_graph_compare.mojo and
transformer/verify_lm_capture.mojo each held a copy of them.

A leaf: it imports the JSON value and nothing else, and runs no lane. Serial by nature: a report's bytes, once a command.
"""
from core.native_json_value import JsonDoc, json_escape_into, json_write


def verify_bytes_text(bytes: List[UInt8]) -> String:
    """A UTF-8 byte list as a String (one copy)."""
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def verify_quoted(text: String) raises -> String:
    """`text` as a JSON string (quotes and escapes)."""
    var dst = List[UInt8]()
    json_escape_into(dst, text)
    return verify_bytes_text(dst)


def verify_text_list(text: String) -> List[UInt8]:
    """A String's UTF-8 bytes as a list."""
    var dst = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one report's bytes)
        dst.append(view[i])
    return dst^


def verify_write_text(path: String, text: String) raises:
    var bytes = verify_text_list(text)
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))


def verify_read_text(path: String) raises -> String:
    with open(path, "r") as fh:
        return fh.read()


def verify_doc_text(doc: JsonDoc, root: Int) raises -> String:
    """A JSON document's text, a newline after it."""
    var dst = List[UInt8]()
    json_write(doc, root, dst)
    dst.append(UInt8(10))
    return verify_bytes_text(dst)


def verify_answer(lines: List[String], code: Int, report_text: String = "") raises -> String:
    """THE ANSWER of a verify command: {"lines": the printed lines, "exit": the exit code, "report": the document or
    report, null for none}. An adapter's CLI prints the lines and exits with the code."""
    var t = String('{"lines": [')
    for k in range(len(lines)):  # small-loop(the printed lines)
        if k > 0:
            t += ", "
        t += verify_quoted(lines[k])
    t += '], "exit": ' + String(code) + ', "report": '
    t += report_text if report_text.byte_length() > 0 else String("null")
    t += "}"
    return t^
