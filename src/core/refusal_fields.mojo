# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIELDS OF A REFUSAL (lane gaps-core, 2026-12-09): a value an exception carries besides its message, answered by
the core in the refusal text itself so every language reads it the same way.

The C interface hands a refusal over as one UTF-8 text ("<Class>: <message>", capi/mojolearn_core.h). A refusal that
also carries named values (the old importers.UnsupportedModel's `.source`, the path the import was given) ends with
one FIELD LINE per value:

    <Class>: <message ...>
    @<name>: <value>

A field line begins with "@" right after a newline; no message line does (a message's own continuation lines, such
as an import refusal's problem lines, begin with two spaces). Each adapter's ONE generic refusal reader takes the
trailing field lines off the text (the message is the text before the first of them, unchanged: `str(e)` stays the
old words) and sets each as an attribute / field of the language's exception (Python: `e.source`). A value never holds
a newline (one is written as a space). Written once per refusal, on the refusal path only.
"""


def refusal_field(name: String, value: String) -> String:
    """One field line, newline first, for appending to a refusal text: "\\n@<name>: <value>"."""
    var clean = String("")
    var b = value.as_bytes()
    var start = 0
    for i in range(len(b)):  # small-loop(the bytes of one field value, on a refusal)
        if b[i] == 10 or b[i] == 13:
            clean += String(value[byte=start:i]) + " "
            start = i + 1
    clean += String(value[byte=start:])
    return "\n@" + name + ": " + clean


def refusal_message(text: String) -> String:
    """`text` without its trailing field lines (the exception's message, class word included)."""
    var at = text.find("\n@")
    if at < 0:
        return text.copy()
    return String(text[byte=0:at])


def refusal_field_value(text: String, name: String) -> String:
    """The value of field `name` of refusal `text`; "" when it has none."""
    var key = "\n@" + name + ": "
    var at = text.find(key)
    if at < 0:
        return String("")
    var start = at + key.byte_length()
    var end = text.find("\n", start)
    if end < 0:
        return String(text[byte=start:])
    return String(text[byte=start:end])
