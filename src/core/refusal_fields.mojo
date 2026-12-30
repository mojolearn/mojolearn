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

THE WARNINGS OF A REFUSED FUNCTION (`refusal_notices`): a function that makes an estimator of its own (cross_val_score)
has no state a caller could read them from after a refusal, so they end its refusal, after every other field line, one a
line in the order they were raised:

    @notice: <category>\\t<text>

`<category>` a MOJOLEARN_NOTICE_CATEGORY_* number; a backslash, a newline and a carriage return of the text are written
"\\\\", "\\n" and "\\r", so that the words come back exact. The refusal read as a RESULT (core/refusal_result.mojo) carries
them as every other RESULT carries its warnings.
"""

#: What a warning line starts with, its newline included.
comptime REFUSAL_NOTICE = "\n@notice: "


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


def refusal_notices(texts: List[String], categories: List[Int]) -> String:
    """The warnings a call gave before it refused, as the lines that end its refusal text (module note); "" for none.
    Refusal path only."""
    var lines = String("")
    for i in range(min(len(texts), len(categories))):  # small-loop(the refused call's warnings: a few)
        lines += String(REFUSAL_NOTICE) + String(categories[i]) + "\t"
        var b = texts[i].as_bytes()
        var start = 0
        for k in range(len(b)):  # small-loop(the bytes of one warning, on a refusal)
            if b[k] == 92 or b[k] == 10 or b[k] == 13:
                lines += String(texts[i][byte=start:k])
                lines += String("\\\\") if b[k] == 92 else (String("\\n") if b[k] == 10 else String("\\r"))
                start = k + 1
        lines += String(texts[i][byte=start:])
    return lines^


def refusal_notice_text(value: String) -> String:
    """The warning's own words of a line's `<text>` (`refusal_notices`)."""
    var words = String("")
    var b = value.as_bytes()
    var start = 0
    var k = 0
    while k + 1 < len(b):  # small-loop(the bytes of one warning, on a refusal)
        if b[k] != 92:
            k += 1
            continue
        words += String(value[byte=start:k])
        words += String("\n") if b[k + 1] == 110 else (String("\r") if b[k + 1] == 114 else String("\\"))
        k += 2
        start = k
    words += String(value[byte=start:])
    return words^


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
