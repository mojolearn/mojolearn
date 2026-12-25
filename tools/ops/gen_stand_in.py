#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE STAND-IN LIBRARY'S GENERATED PART, AT BUILD TIME (the forms test's library: src/capi/tests/stand_in/).

    python3 tools/ops/gen_stand_in.py --out <stage>/capi/tests/stand_in/stand_in_lib.mojo
    python3 tools/ops/gen_stand_in.py --check      validate the inputs, write nothing (rc 1 on a problem)

Writes ONE Mojo library root: the hand-written engine src/capi/tests/stand_in/stand_in.mojo with
  * at its line "# @stand-in-generated-header-words": every integer #define of src/capi/mojolearn_core.h as a
    comptime word H_<NAME> (MOJOLEARN_ dropped), and the dtype and value-kind name tables of the record;
  * at its end: `_stand_in_table_fill`, the stand-in's tables as rows (the canned words, the method table, the stub.*
    functions with their outputs and canned RESULT fields, the named groups and the sized answers, all from
    src/capi/tests/stand_in/canned.json; then every schema function the stand-in answers, with its arrays and declared
    outputs, from src/capi/tests/stand_in/expected_calls.json); THE EXPORT SHELLS from the header's argument counts
    (a header function the engine answers by `def _raising_<name>(...) raises -> Int` gets the `@export` shell that
    calls it and keeps a raised text as the refusal; src/capi/tests/stand_in/shells.json names the ones that forward
    every argument to a core function, "forward", or answer a word, "constant"); and one refusing export per header
    function the engine
    does not define (its exact argument count; it answers the canned "unanswered" words naming it), so a C function
    added to the header is never missing from the library.
Nothing here is checked in: the file is written into the build's staging directory each build, so there is no copy to
keep current. Why tables of rows and not a JSON reader in the library: the rows are compile-time data, the library then
carries no parser (which would be hand-written Mojo), and a bad fixture fails here, by name, before any compile.

--check reads the same inputs and reports: a dtype, header word or unit the fixture names that the header lacks, an
H_<NAME> the engine reads that the header does not define, a canned field whose bytes do not fill its shape.

Serial by nature: three small reads and one write (milliseconds).
"""
import argparse
import json
import os
import re
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADER = os.path.join(ROOT, "src", "capi", "mojolearn_core.h")
ENGINE = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "stand_in.mojo")
CANNED = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "canned.json")
EXPECTED = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "expected_calls.json")
SHELLS = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "shells.json")
WORDS_MARK = "# @stand-in-generated-header-words"
TABLES_MARK = "# @stand-in-generated-tables"

_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_DEFINE = re.compile(r"^#define[ \t]+MOJOLEARN_(\w+)[ \t]+(-?\d+)\b(?!\.)", re.M)
_DECL = re.compile(r"^int64_t\s+(mojolearn_\w+)\s*\(([^;{]*?)\)\s*;", re.M | re.S)
_INCLUDE = re.compile(r'^#include\s+"([\w.]+\.h)"', re.M)
_DEFINED = re.compile(r"^def\s+((?:mojolearn|stub)_\w+)\s*\(", re.M)
_RAISING = re.compile(r"^def\s+_raising_(mojolearn_\w+)\s*\(", re.M)
_H_USED = re.compile(r"\bH_([A-Z0-9_]+)\b")
#: the answer words of a class's own method (stand_in.mojo `_method_answer`; also "state:<class>")
METHOD_ANSWERS = ("mint", "tensor", "values", "scalar", "canned", "path", "none")
#: the value kind flag words (not kinds)
KIND_FLAGS = ("VALUE_STRIDED", "VALUE_BOOLS", "VALUE_LENT", "VALUE_BASE1", "VALUE_UNTYPED")
#: struct formats of one element (a complex element: its two parts)
PACK = {"F32": "<f", "F64": "<d", "I32": "<i", "I64": "<q", "U8": "<B", "F16": "<e", "I8": "<b", "I16": "<h",
        "U16": "<H", "U32": "<I", "U64": "<Q", "BOOL": "<B", "C64": "<ff", "C128": "<dd", "DATETIME": "<q",
        "TIMEDELTA": "<q", "DATETIME_NS": "<q", "BOOL32": "<i"}


class Problem(Exception):
    pass


def header_text(path):
    """The header and every header of its own directory it includes (the functions' and estimators' headers)."""
    seen, parts, todo = set(), [], [os.path.abspath(path)]
    while todo:
        p = todo.pop(0)
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        with open(p, encoding="utf-8") as fh:
            text = fh.read()
        parts.append(text)
        todo += [os.path.join(os.path.dirname(p), n) for n in _INCLUDE.findall(text)]
    return "\n".join(parts)


def defines(path):
    """{NAME: value} of the integer #defines of the main header (MOJOLEARN_ dropped), in order."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    out = {}
    for m in _DEFINE.finditer(text):
        out.setdefault(m.group(1), int(m.group(2)))
    return out


def arg_count(params):
    params = " ".join(params.split())
    if params in ("", "void"):
        return 0
    depth, count = 0, 1
    for ch in params:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            count += 1
    return count


def functions(text):
    """[(name, argument count)] of every function the headers declare, in order (comments removed first)."""
    code = _COMMENT.sub(" ", text)
    out, seen = [], set()
    for m in _DECL.finditer(code):
        if m.group(1) not in seen:
            seen.add(m.group(1))
            out.append((m.group(1), arg_count(m.group(2))))
    return out


def mojo_str(s):
    """A Mojo string literal of `s` (ASCII; newline and tab escaped)."""
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif 0x20 <= ord(ch) < 0x7F:
            out.append(ch)
        else:
            raise Problem("a canned text holds %r, which the rows write only as printable ASCII, newline or tab" % ch)
    return '"%s"' % "".join(out)


class Rows:
    """The generator's view of the header's words: a dtype or a header word by its name."""

    def __init__(self, words):
        self.words = words

    def word(self, name):
        key = name[len("MOJOLEARN_"):] if name.startswith("MOJOLEARN_") else name
        if key not in self.words:
            raise Problem("the header defines no MOJOLEARN_%s" % key)
        return self.words[key]

    def dtype(self, name):
        if name is None:
            return -1
        return self.word("DTYPE_" + name)

    def unit(self, u):
        if u is None:
            return -1
        if u == "BYTES":
            return self.word("FIELD_BYTES")
        if u == "FIXED":
            return self.word("TEXT_FIXED")
        return int(u["code"]) | (int(u.get("multiplier", 1)) << 8)

    def number(self, v):
        return self.word(v) if isinstance(v, str) else v

    def field_bytes(self, f):
        """The stored bytes of a canned field row (its shape filled exactly)."""
        dtype, shape = f["dtype"], f.get("shape") or []
        count = 1
        for e in shape:
            count *= e
        if "hex" in f:
            data = bytes.fromhex(f["hex"])
        elif dtype == "TEXT":
            texts = f.get("texts") or []
            if len(texts) != (count if shape else 1):
                raise Problem("field %s: %d texts for shape %s" % (f["name"], len(texts), shape))
            return b"".join(t.encode("utf-8") + b"\0" for t in texts)
        elif dtype == "NONE":
            return b""
        else:
            if dtype not in PACK:
                raise Problem("field %s: dtype %s has no element form here (give hex)" % (f["name"], dtype))
            values = f.get("values") or []
            if len(values) != count:
                raise Problem("field %s: %d values for shape %s" % (f["name"], len(values), shape))
            fmt = PACK[dtype]
            data = b"".join(struct.pack(fmt, *(self.number(x) for x in (v if isinstance(v, list) else [v])))
                            for v in values)
        return data

    def field_row(self, f, out):
        shape = list(f.get("shape") or [])
        if len(shape) > 3:
            raise Problem("field %s: rank %d (the rows take at most 3)" % (f["name"], len(shape)))
        data = self.field_bytes(f)
        ext = shape + [0] * (3 - len(shape))
        out.append("    t.field(%s, %d, %d, %d, %d, %d, %d, %s)" % (
            mojo_str(f["name"]), self.dtype(f["dtype"]), len(shape), ext[0], ext[1], ext[2],
            self.unit(f.get("unit")), mojo_str(data.hex())))


def output_row(rows, o):
    """One output of a stub.* function as the engine's output() arguments."""
    kind = o.get("kind", "array")
    form = o.get("form") or ("scalar" if kind == "scalar" else "result" if kind == "data" else "dst")
    shape = list(o.get("shape") or [])
    rank = {"scalar": 0, "none": 0, "dst": len(shape)}.get(form, -1)
    form_word = {"scalar": "CALL_FORM_SCALAR", "none": "CALL_FORM_NONE", "dst": "CALL_FORM_DST",
                 "result": "CALL_FORM_RESULT"}[form]
    scalar = o.get("scalar")
    word, number = ("", 1.0)
    if isinstance(scalar, str) and ":" in scalar:
        word = scalar
    elif scalar is not None:
        number = float(scalar)
    ext = shape + [0, 0]
    return "    t.output(%s, %d, %d, %d, %d, %d, %d, %d, %s, %s, %r)" % (
        mojo_str(o["name"]), rows.word("OUTPUT_KIND_" + kind.upper()), rows.dtype(o.get("dtype")), rank,
        rows.word(form_word), ext[0], ext[1], 0, "False", mojo_str(word), number)


def table_rows(rows, canned, expected):
    out = ["def _stand_in_table_fill(mut t: _Table):",
           '    """The stand-in\'s tables (GENERATED by tools/ops/gen_stand_in.py from canned.json and',
           '    expected_calls.json)."""']
    for k, v in (canned.get("words") or {}).items():
        out.append("    t.word(%s, %s)" % (mojo_str(k), mojo_str(v)))
    for m in canned.get("methods") or []:
        inputs = 0
        for w in m.get("inputs") or []:
            inputs |= rows.word(w)
        answer = m.get("answer", "")
        if answer and answer not in METHOD_ANSWERS and not answer.startswith("state:"):
            raise Problem("method %s: answer %r is none of %s or state:<class>" % (
                m["name"], answer, ", ".join(METHOD_ANSWERS)))
        if answer and not m.get("class"):
            raise Problem("method %s: an answer word is a class's own method's (give its \"class\")" % m["name"])
        out.append("    t.method(%s, %d, %d, %d, %d, %d, %s, %d, %d, %s, %s, %s, %r)" % (
            mojo_str(m["name"]), rows.word(m["op"]), inputs, rows.word(m["output"]), m.get("rank", 0),
            m.get("query", -1), mojo_str(m.get("width", "1")), rows.dtype(m.get("call_dtype", "F64")),
            rows.word(m.get("call_form", "MOJOLEARN_CALL_FORM_DST")), mojo_str(m.get("group", "")),
            mojo_str(m.get("class", "")), mojo_str(answer), float(m.get("scalar", 0.0))))
        for o in m.get("outputs") or []:
            out.append("    t.method_output(%s, %d, %d, %s)" % (
                mojo_str(o["name"]), rows.dtype(o["dtype"]), o.get("rank", 2), mojo_str(o.get("absent_when_false", ""))))
    for f in canned.get("functions") or []:
        out.append("    t.function(%s, False, %s, %s, %s)" % (
            mojo_str(f["path"]), mojo_str(f["answer"]), bool(f.get("keep_record", True)),
            bool(f.get("keep_form", True))))
        for a in f.get("arrays") or []:
            out.append("    t.array(%s, %s)" % (mojo_str(a["name"]), bool(a.get("optional", True))))
        for o in f.get("outputs") or []:
            out.append(output_row(rows, o))
    for a in expected.get("answers") or []:
        out.append("    t.function(%s, True, \"schema\", True, True)" % mojo_str(a["path"]))
        for arr in a.get("arrays") or []:
            out.append("    t.array(%s, %s)" % (mojo_str(arr["name"]), bool(arr.get("optional"))))
        for o in a.get("outputs") or []:
            scalar = o["kind"] == "scalar"
            out.append("    t.output(%s, %d, %d, %d, %d, 0, 0, %d, %s, \"\", 1.0)" % (
                mojo_str(o["name"]), rows.word("OUTPUT_KIND_" + o["kind"].upper()), rows.dtype(o["dtype"]),
                0 if scalar else -1, rows.word("CALL_FORM_SCALAR" if scalar else "CALL_FORM_RESULT"),
                0 if scalar else o["rank"], bool(o.get("sparse"))))
    for f in canned.get("functions") or []:
        if "fields" in f:
            out.append("    t.group(%s)" % mojo_str(f["path"]))
            for field in f["fields"]:
                rows.field_row(field, out)
    for name, fields in (canned.get("groups") or {}).items():
        out.append("    t.group(%s)" % mojo_str(name))
        for field in fields:
            rows.field_row(field, out)
    for s in canned.get("sized_answers") or []:
        out.append("    t.sized_answer(%s, %s, %s, %s)" % (mojo_str(s["path"]), mojo_str(s["output"]),
                                                          mojo_str(s["array"]), mojo_str(s["value"])))
        for word, width in (s.get("bytes_per") or {}).items():
            out.append("    t.sized_width(%s, %d)" % (mojo_str(word), width))
    return out


def word_lines(words):
    out = ["# ---- GENERATED by tools/ops/gen_stand_in.py from src/capi/mojolearn_core.h: the header's numbers"]
    out += ["comptime H_%s = %d" % (k, v) for k, v in words.items()]
    out += ["", "", "def _dtype_word_name(d: Int) -> String:"]
    for k, v in words.items():
        if k.startswith("DTYPE_"):
            out += ["    if d == %d:" % v, "        return %s" % mojo_str(k[len("DTYPE_"):])]
    out += ['    return "UNKNOWN"', "", "", "def _value_kind_name(k: Int) -> String:"]
    for k, v in words.items():
        if k.startswith("VALUE_") and k not in KIND_FLAGS:
            out += ["    if k == %d:" % v, "        return %s" % mojo_str(k[len("VALUE_"):])]
    out += ['    return "UNKNOWN"', ""]
    return out


def shell_lines(headers, raising, shells):
    """THE EXPORT SHELLS, from the header: each C function's `@export` signature (its argument count) and body, so no
    shell is hand-written. A function the engine answers by `def _raising_<name>(...) raises -> Int` gets the shell
    that calls it and keeps a raised text as the thread's refusal; one of shells.json's "forward" calls that core
    function with every argument; one of its "constant" answers that word."""
    count = dict(headers)
    out = ["", "", "# ---- GENERATED: the export shells of the header functions the engine answers (shells.json and the"
           " _raising_ bodies)"]
    for name in [n for n, _c in headers if n in raising or n in shells["forward"] or n in shells["constant"]]:
        n = count[name]
        params = ", ".join("a%d: Int" % k for k in range(n))
        args = ", ".join("a%d" % k for k in range(n))
        out += ["", "", "@export", "def %s(%s) abi(\"C\") -> Int:" % (name, params)]
        if name in raising:
            out += ["    try:", "        return _raising_%s(%s)" % (name, args), "    except error:",
                    "        return _fail(CAPI_REFUSED, String(error))"]
        elif name in shells["forward"]:
            out += ["    return %s(%s)" % (shells["forward"][name], args)]
        else:
            out += ["    return %s" % shells["constant"][name]]
    return out


def load_shells(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {"forward": dict(data.get("forward") or {}), "constant": dict(data.get("constant") or {})}


def export_lines(headers, defined):
    out = ["", "", "# ---- GENERATED: every header function the engine does not answer, refused by name", "",
           "def _unanswered(name: String) -> Int:",
           "    try:",
           '        return _fail(CAPI_REFUSED, _words("unanswered").replace("{name}", name))',
           "    except error:",
           "        return _fail(CAPI_REFUSED, String(error))"]
    for name, n in headers:
        if name in defined:
            continue
        args = ", ".join("a%d: Int" % k for k in range(n))
        out += ["", "", "@export", "def %s(%s) abi(\"C\") -> Int:" % (name, args),
                "    return _unanswered(%s)" % mojo_str(name)]
    return out + [""]


def build(header, engine, canned_path, expected_path, shells_path=None):
    shells = load_shells(shells_path or SHELLS)
    words = defines(header)
    rows = Rows(words)
    with open(engine, encoding="utf-8") as fh:
        text = fh.read()
    with open(canned_path, encoding="utf-8") as fh:
        canned = json.load(fh)
    with open(expected_path, encoding="utf-8") as fh:
        expected = json.load(fh)
    # a canned function is the stub's own (stub.*) or a schema function the schema answer does not cover (its inputs or
    # outputs outside gen_expected_calls.py's plain forms); never both, or the directory would hold one path twice
    twice_answered = sorted({f["path"] for f in canned.get("functions") or []}
                            & {a["path"] for a in expected.get("answers") or []})
    if twice_answered:
        raise Problem("canned.json cans functions the schema answer covers (expected_calls.json \"answers\"): "
                      + ", ".join(twice_answered))
    missing = sorted({n for n in _H_USED.findall(text)} - set(words))
    if missing:
        raise Problem("the engine reads H_%s, which src/capi/mojolearn_core.h does not define" % ", H_".join(missing))
    if WORDS_MARK not in text or TABLES_MARK not in text:
        raise Problem("the engine lacks its marker lines (%r, %r)" % (WORDS_MARK, TABLES_MARK))
    headers = functions(header_text(header))
    defined = set(_DEFINED.findall(text))
    declared = {n for n, _c in headers}
    stray = sorted(d for d in defined if d.startswith("mojolearn_") and d not in declared)
    if stray:
        raise Problem("the engine exports functions the header does not declare: " + ", ".join(stray))
    raising = set(_RAISING.findall(text))
    shelled = raising | set(shells["forward"]) | set(shells["constant"])
    unknown = sorted(shelled - declared)
    if unknown:
        raise Problem("a shell (shells.json or a _raising_ body) for functions the header does not declare: "
                      + ", ".join(unknown))
    twice = sorted((defined & shelled) | (raising & (set(shells["forward"]) | set(shells["constant"])))
                   | (set(shells["forward"]) & set(shells["constant"])))
    if twice:
        raise Problem("functions answered twice (an engine export, a _raising_ body, shells.json): " + ", ".join(twice))
    defined = defined | shelled
    lines = text.split("\n")
    out = []
    for line in lines:
        if line.startswith(WORDS_MARK):
            out += word_lines(words)
        elif line.startswith(TABLES_MARK):
            out += (table_rows(rows, canned, expected) + shell_lines(headers, raising, shells)
                    + export_lines(headers, defined))
        else:
            out.append(line)
    summary = ("%d header words, %d header functions (%d answered by the engine, %d refused by name), %d canned "
               "functions, %d schema functions answered" % (
                   len(words), len(headers), len(declared & defined), len(declared - defined),
                   len(canned.get("functions") or []), len(expected.get("answers") or [])))
    return "\n".join(out), summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--header", default=HEADER)
    ap.add_argument("--engine", default=ENGINE)
    ap.add_argument("--canned", default=CANNED)
    ap.add_argument("--expected", default=EXPECTED)
    ap.add_argument("--shells", default=SHELLS)
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    try:
        text, summary = build(a.header, a.engine, a.canned, a.expected, a.shells)
    except (Problem, OSError, ValueError, KeyError) as e:
        print("gen_stand_in: FAIL: %s" % e)
        return 1
    if a.check:
        print("gen_stand_in: inputs valid: " + summary)
        return 0
    if not a.out:
        ap.error("--out is required (or --check)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("gen_stand_in: %s -> %s" % (summary, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
