# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A REFUSAL AS A RESULT'S FIELDS, THE CORE'S ONE RULE (moved unchanged out of capi/mojolearn_core_capi.mojo
`mojolearn_core_last_error_result`, 2026-12-14): the fields a refusal text is answered as, so the C library and the
forms test's stand-in library (src/capi/tests/stand_in/stand_in.mojo) mint the same RESULT from the same text, with
one copy of the rule. The C library's export keeps its NULL check and the thread's text read; it mints these fields.

  refusal_result_fields(text)   "kind" TEXT rank 0 (the class word: the text before the first ": " when it is a
                                capitalised identifier, else "Error"), "message" TEXT rank 0 (the text before its first
                                field line, core/refusal_fields.mojo `refusal_message`), "text" TEXT rank 0 (the whole
                                text), one TEXT rank-0 field per "@<name>" line but "problem" (its value), and "problems":
                                a LIST in "@nesting" of TUPLE items (name, op, why) from the "@problem: <name>\\t<op>\\t
                                <why>" lines, op None (dtype NONE) for a value. The warnings a refused function gave
                                before its refusal (its "@notice" lines, core/refusal_fields.mojo) are the RESULT's
                                notices, as any other RESULT's (core/result_array.mojo `result_notices_append`), and in
                                neither "message" nor "text". And WHAT THE REFUSAL IS, nine TEXT rank-0 fields, each
                                there on every refusal ("" where it states none): "error" the stable identifier,
                                "operation", "argument", "reason", "supported", "see", and the alternatives: "given",
                                "nearest", "instead" (core/error_identifiers.mojo);
                                one a field line of the text gives stands as given.
  refusal_result_fields(text, operation, names)   the same where the caller knows what was called and its arguments
  notice_result_fields(text, operation)           those nine fields alone, of a warning's text

Refusal path only: once per read of a refusal; nothing here runs on a call that succeeds.
"""
from core.result_array import ResultArray, ResultNesting, RESULT_DTYPE_TEXT, result_notices_append
from core.refusal_fields import refusal_message, refusal_field_value, refusal_notice_text, REFUSAL_NOTICE
from core.error_identifiers import error_identity, notice_identity
from core.member_dtypes import MEMBER_NONE


def refusal_text_field(var name: String, value: String) -> ResultArray:
    """A rank-0 TEXT field of one value (its UTF-8 bytes and a NUL). Refusal path only."""
    var bytes = List[UInt8](capacity=value.byte_length() + 1)
    var src = value.as_bytes()
    for b in range(len(src)):  # small-loop(the bytes of one refusal part, on the refusal path)
        bytes.append(src[b])
    bytes.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 0, 1, 0, bytes^)


def _identity_field(mut fields: List[ResultArray], text: String, var name: String, value: String):
    """The identity field `name`, unless a field line of the refusal's own gives it (`refusal_result_fields` mints that)."""
    if refusal_field_value(text, name).byte_length() == 0:
        fields.append(refusal_text_field(name^, value))


def notice_result_fields(text: String, operation: String) -> List[ResultArray]:
    """The nine identity fields of a WARNING's text (core/error_identifiers.mojo `notice_identity`), in a refusal's order.
    Once per warning a caller asks about."""
    var identity = notice_identity(text, operation)
    var fields = List[ResultArray]()
    fields.append(refusal_text_field(String("error"), identity.error))
    fields.append(refusal_text_field(String("operation"), identity.operation))
    fields.append(refusal_text_field(String("argument"), identity.argument))
    fields.append(refusal_text_field(String("reason"), identity.reason))
    fields.append(refusal_text_field(String("supported"), identity.supported))
    fields.append(refusal_text_field(String("see"), identity.see))
    fields.append(refusal_text_field(String("given"), identity.given))  # (the last three are "" of a warning: it refuses nothing)
    fields.append(refusal_text_field(String("nearest"), identity.nearest))
    fields.append(refusal_text_field(String("instead"), identity.instead))
    return fields^


def refusal_result_fields(text: String) raises -> List[ResultArray]:
    """The RESULT fields of refusal `text` alone: what was called is read from its words."""
    return refusal_result_fields(text, String(""), List[String]())


def refusal_result_fields(text: String, operation: String, names: List[String]) raises -> List[ResultArray]:
    """The RESULT fields of refusal `text` (module note), in the order the C library has always minted them, the
    identity's after them. `operation`, `names`: what was called and its arguments' names ("" and none: not known)."""
    var message = refusal_message(text)
    var kind = String("Error")
    var colon = message.find(": ")
    if colon > 0:
        var word = String(message[byte=0:colon])
        var b = word.as_bytes()
        var ok = b[0] >= 65 and b[0] <= 90
        for i in range(len(b)):  # small-loop(the bytes of the class word)
            var c = b[i]
            ok = ok and ((c >= 48 and c <= 57) or (c >= 65 and c <= 90) or (c >= 97 and c <= 122) or c == 95)
        if ok:
            kind = word^
    var fields = List[ResultArray]()
    fields.append(refusal_text_field(String("kind"), kind))
    fields.append(refusal_text_field(String("message"), message))
    var told = text.find(String(REFUSAL_NOTICE))  # (the warnings are the last lines)
    fields.append(refusal_text_field(String("text"), String(text[byte=0:told]) if told >= 0 else text.copy()))
    var identity = error_identity(message, kind, operation, names)
    _identity_field(fields, text, String("error"), identity.error)
    _identity_field(fields, text, String("operation"), identity.operation)
    _identity_field(fields, text, String("argument"), identity.argument)
    _identity_field(fields, text, String("reason"), identity.reason)
    _identity_field(fields, text, String("supported"), identity.supported)
    _identity_field(fields, text, String("see"), identity.see)
    _identity_field(fields, text, String("given"), identity.given)
    _identity_field(fields, text, String("nearest"), identity.nearest)
    _identity_field(fields, text, String("instead"), identity.instead)
    var notices = List[String]()
    var categories = List[Int]()
    var nesting = ResultNesting()
    var problems = 0
    var at = text.find("\n@")
    while at >= 0:  # small-loop(the refusal's field lines: a few)
        var end = text.find("\n@", at + 2)
        var line = String(text[byte=at + 2:end]) if end >= 0 else String(text[byte=at + 2:])
        var sep = line.find(": ")
        if sep > 0:
            var name = String(line[byte=0:sep])
            var value = String(line[byte=sep + 2:])
            if name == "problem":
                var parts = value.split("\t")
                var base = "problems." + String(problems)
                for p in range(3):  # small-loop(a problem's name, op and why)
                    var part = String(parts[p]) if p < len(parts) else String("")
                    if p == 1 and part.byte_length() == 0:
                        fields.append(ResultArray(base + "." + String(p), MEMBER_NONE, 0, 0, 0, List[UInt8]()))
                    else:
                        fields.append(refusal_text_field(base + "." + String(p), part))
                nesting.as_tuple(base, 3)
                problems += 1
            elif name == "notice" and value.find("\t") > 0:
                var tab = value.find("\t")
                categories.append(Int(String(value[byte=0:tab])))
                notices.append(refusal_notice_text(String(value[byte=tab + 1:])))
            else:
                fields.append(refusal_text_field(name^, value))
        at = end
    if problems > 0:
        nesting.as_list(String("problems"), problems)
    var reserved = nesting.fields()
    for i in range(len(reserved)):  # small-loop(the three nesting fields)
        fields.append(reserved[i].copy())
    result_notices_append(fields, notices, categories)
    return fields^
