# SPDX-License-Identifier: Apache-2.0
"""THE PARAMETERS THAT A GENERATED FUNCTION NEVER READS (lane fix-cpp-args, 2026-12-10: the conformal fit took X_train and
y_train and sent only fit_params_arrays, the caller's data dropped without a word; no compiler of these languages refuses it).

A template reads the text it has just written: for each function in it, whether the body names every parameter. Generation
FAILS naming the function and the parameter: each is sent under its core name, or written the way the language says that it is
unread on purpose. The reading is here once; a template gives what is its language's own:

    functions(lines)     yields (line number from 0, the function's name, its parameter list's text, its body's text) of the
                         functions in the emitted lines, as code (`code_only`, `closing`, `braced`)
    names(parameters)    the names in a parameter list's text (`pieces`)

It reads text, no plan, and writes nothing. One pass over the emitted lines, a body skipped whole: serial by nature.
"""
import re


class UnusedParameter(Exception):
    """A generated function names a parameter its body never reads, or has a head this reading cannot see whole. Not a Refused
    nor a ValueError: no caller turns it into a line of what is not offered."""


def code_only(line, literal, uses=None):
    """`line` as code: what the pattern `literal` matches at a quote emptied (a key "X_train" is no use of X_train), its // and
    /* */ comments removed. One scan from the left: an apostrophe in a comment opens no literal, a // in a text no comment.
    `uses(a literal's text)` answers the code that the literal holds (Rust's format captures)."""
    out, k, n = [], 0, len(line)
    while k < n:
        if line.startswith("//", k):
            break
        if line.startswith("/*", k):
            end = line.find("*/", k + 2)
            out.append(" ")
            k = n if end < 0 else end + 2
            continue
        found = literal.match(line, k) if line[k] in "\"'`" else None
        if found:
            out.append(line[k] * 2 + (uses(found.group(0)) if uses else ""))
            k = found.end()
            continue
        out.append(line[k])
        k += 1
    return "".join(out)


def closing(text, start, opening="(", ending=")"):
    """The index of the bracket that closes the one at text[start], or -1 when it does not close in `text`. `opening` and
    `ending`: the brackets counted."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] in opening:
            depth += 1
        elif text[k] in ending:
            depth -= 1
            if depth == 0:
                return k
    return -1


def pieces(text, opening="([{", ending=")]}"):
    """`text` cut at its commas outside brackets, as it stands (an empty piece included)."""
    parts, depth, start = [], 0, 0
    for k, ch in enumerate(text):
        if ch in opening:
            depth += 1
        elif ch in ending:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:k])
            start = k + 1
    return parts + [text[start:]]


def braced(code, i, segment):
    """(the text from the "{" that `segment`, the end of line `i` of `code`, begins with to the "}" that closes it; the number of
    that line)."""
    body, depth = "", 0
    while True:
        for k, ch in enumerate(segment):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return body + segment[:k + 1], i
        body += segment + "\n"
        i += 1
        if i >= len(code):
            return body, i
        segment = code[i]


def unused(text, functions, names):
    """Every (line number, function, parameter) of `text`'s functions whose body never names a parameter of its own."""
    return [(i + 1, function, name) for i, function, parameters, body in functions(text.split("\n"))
            for name in names(parameters) if not re.search(r"\b%s\b" % re.escape(name), body)]


def none_unused(template, path, text, found, advice=""):
    """`text` when `found` (`unused`) is empty; else generation FAILS, naming each, with what the language does about it."""
    if found:
        raise UnusedParameter("%s: %s: %d named parameter(s) the generated body never sends: %s%s" % (
            template, path, len(found), "; ".join("line %d %s(... %s ...)" % u for u in found[:20]), advice))
    return text
