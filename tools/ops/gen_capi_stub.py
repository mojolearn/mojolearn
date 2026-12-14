#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE STUB'S EXPORT LIST, FROM THE HEADER (lane w18-stub, 2026-12-12; the light adapter tier, tools/ops/adapter_forms.sh).

The stub core library (src/capi/tests/stub/mojolearn_stub.c) answers the forms an adapter passes and reads; it must
still EXPORT EVERY FUNCTION of the public header with its exact signature, because an adapter declares or looks up every
entry at load (Python's ctypes table, Julia's dlsym loop, Go / Rust / C++ / R linking) and refuses a library that lacks
one. This step writes those exports, so a C function added to the header can never be missing from the stub:

    python3 tools/ops/gen_capi_stub.py --out <build>/stub_exports_generated.c

reads src/capi/mojolearn_core.h (every top-level declaration `int64_t mojolearn_<name>(...);`) and the stub source
(every function it DEFINES, `int64_t mojolearn_<name>(` at the start of a line), and writes one C file that defines each
header function the stub does not, with the header's own parameter list, answering the stub's refusal
(`mojolearn_stub_unanswered("<name>")`: return 1 and the words "NotImplementedError: mojolearn stub library: <name> is
not answered by the stub"). The file is written at build time into the build directory, never checked in, so there is
no generated copy to keep current. tools/tests/test_capi_stub.py checks the parse against the header.

    --header PATH   the header (default src/capi/mojolearn_core.h)
    --stub PATH     the stub source (default src/capi/tests/stub/mojolearn_stub.c)
    --manifest PATH the schema manifest (default src/capi/mojolearn_api.json): THE SCHEMA FUNCTIONS' TABLE
    --out PATH      the C file to write (required unless --list)
    --list          print one line per header function, "stub <name>" or "default <name>", and write nothing

THE SCHEMA FUNCTIONS' TABLE: the same file also defines the stub's table of the functions the forms test's typed
cases may call (tools/ops/adapter_templates/plan.py `forms_answerable_functions`, from the manifest's plans): each one's
path, its array names and which are optional, its outputs' names, kinds, dtypes and ranks, read by the stub through
`stub_schema_count` / `_path` / `_n_arrays` / `_array` / `_n_outputs` / `_output`. Data only: the stub answers each
call with canned outputs and records it. A missing manifest gives an empty table (said on the summary line).

Serial by nature: one pass over one header (113 declarations, milliseconds) and one read of the manifest (a second);
nothing to split across cores. Imports the adapter templates' plan module (no package), compiles nothing.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADER = os.path.join(ROOT, "src", "capi", "mojolearn_core.h")
STUB = os.path.join(ROOT, "src", "capi", "tests", "stub", "mojolearn_stub.c")
MANIFEST = os.path.join(ROOT, "src", "capi", "mojolearn_api.json")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#: an output's kind word -> the header's MOJOLEARN_OUTPUT_KIND_* name
_KIND_WORDS = {"scalar": "MOJOLEARN_OUTPUT_KIND_SCALAR", "array": "MOJOLEARN_OUTPUT_KIND_ARRAY",
               "data": "MOJOLEARN_OUTPUT_KIND_DATA"}

_COMMENT = re.compile(r"/\*.*?\*/", re.S)
# a top-level declaration: at the start of a line, the return type, the name, the parameters, the semicolon
_DECL = re.compile(r"^int64_t\s+(mojolearn_\w+)\s*\(([^;{]*?)\)\s*;", re.M | re.S)
# a definition in the stub: at the start of a line, the same return type and name, an opening parenthesis
_DEF = re.compile(r"^int64_t\s+(mojolearn_\w+)\s*\(", re.M)


def header_functions(text):
    """[(name, parameter list)] of every function the header declares, in its order; comments removed first, so a
    declaration quoted in a comment is not one."""
    code = _COMMENT.sub(" ", text)
    out = []
    seen = set()
    for m in _DECL.finditer(code):
        name = m.group(1)
        if name in seen:
            raise SystemExit("gen_capi_stub: %s is declared twice in the header" % name)
        seen.add(name)
        params = " ".join(m.group(2).split())
        out.append((name, params))
    return out


_INCLUDE = re.compile(r'^#include\s+"([\w.]+\.h)"', re.M)


def header_text(path):
    """The header and every header of its own directory it includes (mojolearn_estimators.h, which includes
    mojolearn_functions.h), so a function declared in any of them is found."""
    seen, parts, todo = set(), [], [os.path.abspath(path)]
    while todo:
        p = todo.pop(0)
        if p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        with open(p, encoding="utf-8") as f:
            text = f.read()
        parts.append(text)
        todo += [os.path.join(os.path.dirname(p), n) for n in _INCLUDE.findall(text)]
    return "\n".join(parts)


def stub_definitions(text):
    """The names of the mojolearn_* functions the stub source defines (comments removed first)."""
    return [m.group(1) for m in _DEF.finditer(_COMMENT.sub(" ", text))]


def _c_text(s):
    """A C string literal of `s` (the names are identifiers and dotted paths; quotes and backslashes escaped)."""
    return '"%s"' % s.replace("\\", "\\\\").replace('"', '\\"')


def schema_cases(manifest_path):
    """The schema functions the stub answers: src/capi/tests/stand_in/expected_calls.json "answers" (written from the
    schema alone by tools/ops/gen_expected_calls.py; was the adapter plans' forms_answerable_functions, so the stub
    answered in the plans' own forms). `manifest_path` is kept for the command line; [] when the file is absent."""
    path = os.path.join(ROOT, "src", "capi", "tests", "stand_in", "expected_calls.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        answers = json.load(f).get("answers") or []
    return [{"path": a["path"],
             "plan": {"arrays": a["arrays"], "outputs": [{"name": o["name"], "sparse": o["sparse"]} for o in a["outputs"]]},
             "outputs": [(o["name"], o["kind"], o["dtype"], o["rank"]) for o in a["outputs"]]} for a in answers]


def render_schema(cases):
    """The C lines of the schema functions' table and its six accessors (an empty table: count 0)."""
    paths, n_arrays, a_first, a_names, a_optional = [], [], [], [], []
    n_outputs, o_first, o_names, o_kinds, o_dtypes, o_ranks, o_sparse = [], [], [], [], [], [], []
    for c in cases:
        f = c["plan"]
        # an output the manifest declares sparse is answered as the core writes one: the dotted CSR fields
        sparse = {o.get("name") for o in f.get("outputs") or [] if o.get("sparse")}
        paths.append(_c_text(c["path"]))
        arrays = f.get("arrays") or []
        a_first.append(str(len(a_names)))
        n_arrays.append(str(len(arrays)))
        for a in arrays:
            a_names.append(_c_text(a.get("name", "")))
            a_optional.append("1" if a.get("optional") else "0")
        o_first.append(str(len(o_names)))
        n_outputs.append(str(len(c["outputs"])))
        for name, kind_word, dtype, rank in c["outputs"]:
            o_names.append(_c_text(name))
            o_kinds.append(_KIND_WORDS[kind_word])
            o_dtypes.append("MOJOLEARN_DTYPE_" + dtype)
            o_ranks.append(str(rank))
            o_sparse.append("1" if name in sparse else "0")

    def table(ctype, name, items):
        return ["static const %s %s[] = {%s};" % (ctype, name, ", ".join(items) if items else "0")]

    lines = ["/* THE SCHEMA FUNCTIONS (plan.py forms_answerable_functions, from capi/mojolearn_api.json): %d functions */"
             % len(cases)]
    lines += table("char *const", "S_PATHS", paths) if paths else ["static const char *const S_PATHS[] = {\"\"};"]
    lines += table("int64_t", "S_N_ARRAYS", n_arrays) + table("int64_t", "S_A_FIRST", a_first)
    lines += table("char *const", "S_A_NAMES", a_names) if a_names else ["static const char *const S_A_NAMES[] = {\"\"};"]
    lines += table("int64_t", "S_A_OPTIONAL", a_optional)
    lines += table("int64_t", "S_N_OUTPUTS", n_outputs) + table("int64_t", "S_O_FIRST", o_first)
    lines += table("char *const", "S_O_NAMES", o_names) if o_names else ["static const char *const S_O_NAMES[] = {\"\"};"]
    lines += table("int64_t", "S_O_KINDS", o_kinds) + table("int64_t", "S_O_DTYPES", o_dtypes)
    lines += table("int64_t", "S_O_RANKS", o_ranks) + table("int64_t", "S_O_SPARSE", o_sparse)
    lines += [
        "int64_t stub_schema_count(void) { return %d; }" % len(cases),
        "const char *stub_schema_path(int64_t f) { return S_PATHS[f]; }",
        "int64_t stub_schema_n_arrays(int64_t f) { return S_N_ARRAYS[f]; }",
        "const char *stub_schema_array(int64_t f, int64_t k, int64_t *optional) {",
        "    if (optional != NULL) *optional = S_A_OPTIONAL[S_A_FIRST[f] + k];",
        "    return S_A_NAMES[S_A_FIRST[f] + k];",
        "}",
        "int64_t stub_schema_n_outputs(int64_t f) { return S_N_OUTPUTS[f]; }",
        "const char *stub_schema_output(int64_t f, int64_t k, int64_t *kind, int64_t *dtype, int64_t *rank) {",
        "    int64_t at = S_O_FIRST[f] + k;",
        "    if (kind != NULL) *kind = S_O_KINDS[at];",
        "    if (dtype != NULL) *dtype = S_O_DTYPES[at];",
        "    if (rank != NULL) *rank = S_O_RANKS[at];",
        "    return S_O_NAMES[at];",
        "}",
        "int64_t stub_schema_output_sparse(int64_t f, int64_t k) { return S_O_SPARSE[S_O_FIRST[f] + k]; }",
        "",
    ]
    return lines


def render(functions, defined, cases=()):
    """The generated C file: a default definition of each header function the stub does not define, then the schema
    functions' table of `cases` (forms_answerable_functions; none: an empty table)."""
    lines = [
        "/* SPDX-License-Identifier: Apache-2.0",
        " * GENERATED by tools/ops/gen_capi_stub.py from src/capi/mojolearn_core.h: do not edit. The header functions the",
        " * stub (src/capi/tests/stub/mojolearn_stub.c) does not answer, each exported with the header's parameter list and",
        " * refused in the stub's words. */",
        '#include "mojolearn_core.h"',
        "#include <stddef.h>",
        "",
        "int64_t mojolearn_stub_unanswered(const char *name);",
        "",
    ]
    for name, params in functions:
        if name in defined:
            continue
        lines.append("int64_t %s(%s) {" % (name, params))
        lines.append('    return mojolearn_stub_unanswered("%s");' % name)
        lines.append("}")
        lines.append("")
    lines += render_schema(list(cases))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--header", default=HEADER)
    p.add_argument("--stub", default=STUB)
    p.add_argument("--manifest", default=MANIFEST)
    p.add_argument("--out")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    functions = header_functions(header_text(a.header))
    with open(a.stub, encoding="utf-8") as f:
        defined = set(stub_definitions(f.read()))
    names = {n for n, _p in functions}
    stray = sorted(d for d in defined if d not in names and not d.startswith("mojolearn_stub_"))
    if stray:
        raise SystemExit("gen_capi_stub: the stub defines functions the header does not declare: " + ", ".join(stray))
    if a.list:
        for name, _params in functions:
            print("%s %s" % ("stub" if name in defined else "default", name))
        return 0
    if not a.out:
        p.error("--out is required (or --list)")
    cases = schema_cases(a.manifest)
    text = render(functions, defined, cases)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, a.out)
    print("gen_capi_stub: %d header functions, %d answered by the stub, %d defaults, %d schema functions%s -> %s"
          % (len(functions), len(defined & names), len(functions) - len(defined & names), len(cases),
             "" if cases else " (no manifest at %s)" % a.manifest, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
