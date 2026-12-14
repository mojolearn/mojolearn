#!/usr/bin/env python3
"""THE CORE HEADER GENERATOR (lane w141, 2026-12-14; Andrew: "generate ... mojolearn_core.h from the schema").

capi/mojolearn_core.h, the flat C interface of the core library, is GENERATED (as capi/mojolearn_estimators.h and
capi/mojolearn_functions.h are) and is never edited by hand. Its two inputs:

    capi/mojolearn_core_capi.mojo     the library root, read only: every `@export def mojolearn_<name>(...) abi("C")
                                      -> Int` gives a function's name and its arguments' names and count
    capi/mojolearn_core_header.json   what the Mojo source cannot give: the C type of each argument (the Mojo side
                                      takes `Int` for every pointer and integer), the constants and their documentation,
                                      the ABI number, the order and the section titles, each function's documentation

so the header can never declare a function the library does not export, miss one it does, or disagree with it on an
argument's count or name. (The paths are import-root-relative: the files are under src/.)

    python3 tools/ops/gen_core_header.py            write capi/mojolearn_core.h
    python3 tools/ops/gen_core_header.py --check    rc 1 when the header on disk differs from what the inputs give, an
                                                    exported function has no entry in the data file, the data file
                                                    names a function that is not exported, or it breaks a rule below

THE DATA FILE. Top level: "about" (lines that describe the file; not written into the header), "abi_version" (the
interface number, written as MOJOLEARN_CORE_ABI_VERSION: tools/ops/check_capi_header.py ties it to capi/capi_abi.mojo
CAPI_ABI_VERSION, as before) and "items", the header in order after its SPDX and GENERATED lines. Each item is one of:

    {"text": [line, ...]}                    lines written as they are (comments, #define lines, typedefs, blanks)
    {"section": title, "width": w}           the section line "/* ---- <title> ---...--- */", w characters long;
                                             without "width": "/* ---- <title> */"
    {"abi": "MOJOLEARN_CORE_ABI_VERSION"}    the line "#define MOJOLEARN_CORE_ABI_VERSION <abi_version>" (once)
    {"function": name, "args": [[decl, ...], ...], "doc": [line, ...], "indent": n,
     "renamed": [{"position": k, "c": c_name, "export": mojo_name}, ...]}
                                             one prototype `int64_t <name>(<decl>, ...);`. "args": its C declarations
                                             ("const double *params"), one list per line of the prototype, the lines
                                             joined with ",": no argument is [] and writes `(void)`. "doc" (optional):
                                             the comment lines written just above the prototype. "indent" (optional):
                                             the continuation lines' indent (default: under the first argument).
                                             "renamed" (optional): each C argument whose name differs from the Mojo
                                             export's, exactly: its 0-based position, its C name and the export's
                                             name there (all three must still hold, or the entry is stale).

THE RULES (each break is one problem line; every problem is collected before the run stops): an unknown key at any
level or a value of the wrong JSON shape; a function named twice, one the library does not @export, an INTERNAL export
(tools/ops/check_capi_header.py INTERNAL_EXPORTS, which never enters the header), or an exported public function with
no entry; an argument count other than the export's; an argument name other than the export's at a position "renamed"
does not name, or a "renamed" entry whose position, C name or export name no longer holds; an export whose argument or
return is of a Mojo type other than Int; an `@export` (at any line start, with arguments or not) that is not `@export`
over `def mojolearn_<name>(...) abi("C") -> Int:`; a C argument passed by value that is not int64_t (a Mojo Int is
one 64-bit integer word: it is a pointer or an int64_t, never a double or a narrower integer); a text or doc line that
declares a `mojolearn_` function, names `mojolearn_<name>(` outside a comment line, or defines
MOJOLEARN_CORE_ABI_VERSION itself (those lines come from their items).

These rules are the header-against-exports comparison tools/ops/check_capi_header.py made until lane w141 (a
declaration the library does not export: data_problems "does not @export it"; an export the header does not declare:
"has no \"function\" item for"; another argument count: function_problems "takes N arguments"), made on the header's
inputs: --check also requires the header on disk to be exactly their render, so its prototypes are the function items.

What reads the header is unchanged by its being generated: tools/ops/check_capi_header.py (the defines against the Mojo
constants, the internal entries and the required entries), tools/ops/gen_capi_stub.py, tools/ops/capi_build.sh and
capi_split.py (the exported symbol list), the adapter templates of tools/ops/gen_adapters.py (their C declarations),
the C test programs under capi/tests/. Run this generator before tools/ops/gen_adapters.py (its templates read the header).

One output file from one data file and one Mojo source: serial by nature (a single unit, well under a second).
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIBRARY = "capi/mojolearn_core_capi.mojo"
DATA = "capi/mojolearn_core_header.json"
HEADER = "capi/mojolearn_core.h"

#: the lines after the SPDX line: what the header is made from (the convention of capi/mojolearn_estimators.h)
GENERATED_LINES = (" * GENERATED by tools/ops/gen_core_header.py from capi/mojolearn_core_header.json and the @export",
                   " * functions of capi/mojolearn_core_capi.mojo; do not edit.")
SPDX_LINE = "/* SPDX-License-Identifier: Apache-2.0"
ABI_DEFINE = "MOJOLEARN_CORE_ABI_VERSION"

#: every `@export` decorator at a line's start, indented or with arguments too, and the name of the def or fn after it
#: (past decorators, comments and blank lines). Audit w14xa (2026-12-14): it read only `@export` alone on its line
#: directly over `def mojolearn_...`, so an `@export(...)`, an `fn`, a comment between, an indented export or another
#: name was in neither form and silently missed; now every @export the full form does not read is a problem
EXPORT_ANY_RE = re.compile(r"^[ \t]*@export\b[^\n]*\n(?:[ \t]*(?:@|#)[^\n]*\n|[ \t]*\n)*"
                           r"[ \t]*(?:(?:def|fn)[ \t]+(\w+))?", re.M)
#: the full form: name, the argument list (across lines), the return type
EXPORT_RE = re.compile(r"^@export[ \t]*\n(?:@\w+[^\n]*\n)*def[ \t]+(mojolearn_\w+)[ \t]*\(([^)]*)\)[ \t]*"
                       r"abi\(\"C\"\)[ \t]*(?:->[ \t]*([^:\n]+?))?[ \t]*:", re.M)
MOJO_ARG_RE = re.compile(r"^([A-Za-z_]\w*)[ \t]*:[ \t]*([A-Za-z_][\w\[\], ]*?)$")
#: a C declaration: its type, then its name
C_DECL_RE = re.compile(r"^(.*?)([A-Za-z_]\w*)$")
#: the C types a declaration may have: a base type, then pointer levels, each optionally const
C_TYPE_RE = re.compile(r"^(?:const )?[A-Za-z_]\w*(?: ?\*(?:const )?)*$")
#: lines no text or doc item may hold (they come from their items)
PROTO_LINE_RE = re.compile(r"^\s*int64_t\s+mojolearn_\w+\s*\(")
#: audit w14xa (2026-12-14): a `mojolearn_<name>(` outside a comment line in a text or doc item is a declaration of
#: some other form (another return type, the name on a line of its own) that the export comparison would not see: the
#: header's only such lines are the function items' prototypes. A comment line starts with /*, * or //.
CODE_CALL_RE = re.compile(r"\bmojolearn_\w+\s*\(")
COMMENT_LINE_RE = re.compile(r"^\s*(?:/\*|\*|//)")
ABI_LINE_RE = re.compile(r"^\s*#\s*define\s+%s\b" % ABI_DEFINE)

TOP_KEYS = {"about", "abi_version", "items"}
ITEM_KEYS = {"text": {"text"}, "section": {"section", "width"}, "abi": {"abi"},
             "function": {"function", "args", "doc", "indent", "renamed"}}
RENAMED_KEYS = {"position", "c", "export"}


def internal_exports():
    """tools/ops/check_capi_header.py INTERNAL_EXPORTS: the library's internal entries (never in the header). One list,
    read from that check (it defines it beside the rule that keeps them out of the header and the manifest)."""
    spec = importlib.util.spec_from_file_location("check_capi_header", Path(__file__).resolve().parent /
                                                  "check_capi_header.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.INTERNAL_EXPORTS)


def parse_exports(text):
    """({name: {"args": [mojo argument names], "line": n}} in source order, [problems]) of the library root's text."""
    exports = {}
    problems = []
    for m in EXPORT_RE.finditer(text):
        name, arglist, ret = m.group(1), m.group(2), (m.group(3) or "").strip()
        line = text.count("\n", 0, m.start()) + 1
        line += m.group(0).count("\n", 0, m.group(0).index("def"))  # the def line, past the decorators
        if name in exports:
            problems.append("%s:%d exports %s twice" % (LIBRARY, line, name))
            continue
        if ret != "Int":
            problems.append("%s:%d %s returns %s; the header's functions return int64_t (Mojo Int)" % (
                LIBRARY, line, name, ret or "nothing"))
        names = []
        for part in [p.strip() for p in arglist.split(",")]:
            if not part:
                continue
            a = MOJO_ARG_RE.match(part)
            if not a:
                problems.append("%s:%d %s: argument %r is not `name: Type`" % (LIBRARY, line, name, part))
                continue
            if a.group(2).strip() != "Int":
                problems.append("%s:%d %s: argument %s is %s; a C argument of the header is one Int word" % (
                    LIBRARY, line, name, a.group(1), a.group(2).strip()))
            names.append(a.group(1))
        exports[name] = {"args": names, "line": line}
    starts = {m.start() for m in EXPORT_RE.finditer(text)}
    for m in EXPORT_ANY_RE.finditer(text):
        if m.start() not in starts:
            name = m.group(1) or "(no def follows)"
            problems.append('%s:%d @export %s is not `@export` over `def mojolearn_<name>(...) abi("C") -> Int:`'
                            % (LIBRARY, text.count("\n", 0, m.end()) + 1, name))
    return exports, problems


def _lines_problems(where, lines):
    if not isinstance(lines, list) or not all(isinstance(s, str) for s in lines):
        return ["%s: must be a list of strings" % where]
    out = []
    for k, s in enumerate(lines):
        if "\n" in s or "\r" in s:
            out.append("%s line %d holds a line break" % (where, k + 1))
        elif PROTO_LINE_RE.match(s):
            out.append("%s line %d declares a function (%s): a function is a \"function\" item" % (where, k + 1, s))
        elif CODE_CALL_RE.search(s) and not COMMENT_LINE_RE.match(s):
            out.append("%s line %d names a mojolearn_ function outside a comment (%s): a declaration is a "
                       "\"function\" item, prose is a comment line" % (where, k + 1, s))
        elif ABI_LINE_RE.match(s):
            out.append("%s line %d defines %s: it is the \"abi\" item, from \"abi_version\"" % (where, k + 1,
                                                                                               ABI_DEFINE))
    return out


def c_arg(decl):
    """(C type, name) of one C declaration, or None when it is not one."""
    m = C_DECL_RE.match(decl.strip()) if isinstance(decl, str) else None
    if not m or not m.group(1).strip():
        return None
    return m.group(1).strip(), m.group(2)


def function_problems(item, where, exports):
    """The problems of one function item against its export."""
    name = item["function"]
    out = []
    args = item.get("args")
    if not isinstance(args, list) or not all(isinstance(line, list) and line for line in args):
        return ["%s: \"args\" must be a list of non-empty lists of C declarations ([] for no argument)" % where]
    decls = [d for line in args for d in line]
    parsed = []
    for d in decls:
        p = c_arg(d)
        if p is None or not C_TYPE_RE.match(p[0]):
            out.append("%s: %r is not a C declaration `<type> <name>`" % (where, d))
            continue
        if "*" not in p[0] and p[0] != "int64_t":
            out.append("%s: %s is passed by value as %s; the export takes one Int word: int64_t or a pointer" % (
                where, p[1], p[0]))
        parsed.append(p)
    if "doc" in item:
        out.extend(_lines_problems("%s \"doc\"" % where, item["doc"]))
    if "indent" in item and (not isinstance(item["indent"], int) or isinstance(item["indent"], bool)
                             or item["indent"] < 0):
        out.append("%s: \"indent\" must be a whole number of spaces" % where)
    # audit w14xa (2026-12-14): "renamed" was {c name: export name}, matched by name at any position, so a pair could
    # stand for a swap or follow an argument that moved. Now each entry is exact: {"position": the 0-based argument,
    # "c": its C name, "export": the export's name there}; an entry whose position or either name no longer holds is
    # refused (stale), and so is a position named twice or an entry for two equal names
    renamed = item.get("renamed", [])
    entries = {}
    if not isinstance(renamed, list):
        out.append("%s: \"renamed\" must be a list of {\"position\", \"c\", \"export\"} entries" % where)
        renamed = []
    for r in renamed:
        if (not isinstance(r, dict) or set(r) != RENAMED_KEYS or not isinstance(r["position"], int)
                or isinstance(r["position"], bool) or not isinstance(r["c"], str) or not isinstance(r["export"], str)):
            out.append("%s: \"renamed\" entry %r must be {\"position\": n, \"c\": name, \"export\": name}" % (where, r))
        elif r["position"] in entries:
            out.append("%s: \"renamed\" names argument %d twice" % (where, r["position"]))
        elif r["c"] == r["export"]:
            out.append("%s: \"renamed\" entry for argument %d maps %s to itself" % (where, r["position"], r["c"]))
        else:
            entries[r["position"]] = r
    if name not in exports or len(parsed) != len(decls):
        return out
    mojo = exports[name]["args"]
    at = "%s:%d" % (LIBRARY, exports[name]["line"])
    if len(decls) != len(mojo):
        out.append("%s: %s takes %d arguments, its export (%s) %d" % (where, name, len(decls), at, len(mojo)))
        return out
    for position, ((ctype, cname), mname) in enumerate(zip(parsed, mojo)):
        r = entries.pop(position, None)
        if r is not None and (r["c"], r["export"]) != (cname, mname):
            out.append("%s: \"renamed\" argument %d is %s -> %s, the declaration and its export (%s) say %s -> %s: "
                       "stale" % (where, position, r["c"], r["export"], at, cname, mname))
        elif r is None and cname != mname:
            out.append("%s: argument %d %s is %s in its export (%s); name it so, or add a \"renamed\" entry "
                       "{\"position\": %d, \"c\": \"%s\", \"export\": \"%s\"}" % (where, position, cname, mname, at,
                                                                                position, cname, mname))
    for position in sorted(entries):
        out.append("%s: \"renamed\" names argument %d, which %s does not have: stale" % (where, position, name))
    return out


def data_problems(data, exports, internal):
    """Every problem of the data file against the exports (and the internal entries, which it must not carry)."""
    if not isinstance(data, dict):
        return ["%s: the top level must be an object" % DATA]
    out = ["%s: unknown key %r at the top level" % (DATA, k) for k in sorted(set(data) - TOP_KEYS)]
    for k in sorted(TOP_KEYS - set(data)):
        out.append("%s: the top level has no %r" % (DATA, k))
    if "about" in data:
        out.extend(_lines_problems("%s \"about\"" % DATA, data["about"]))
    abi = data.get("abi_version")
    if "abi_version" in data and (not isinstance(abi, int) or isinstance(abi, bool) or abi <= 0):
        out.append("%s: \"abi_version\" must be a positive whole number" % DATA)
    items = data.get("items")
    if not isinstance(items, list):
        return out + ["%s: \"items\" must be a list" % DATA]
    seen = {}
    abi_items = 0
    for i, item in enumerate(items):
        where = "%s item %d" % (DATA, i)
        if not isinstance(item, dict):
            out.append("%s: must be an object" % where)
            continue
        kinds = [k for k in ITEM_KEYS if k in item]
        if len(kinds) != 1:
            out.append("%s: must have exactly one of %s" % (where, ", ".join(sorted(ITEM_KEYS))))
            continue
        kind = kinds[0]
        for k in sorted(set(item) - ITEM_KEYS[kind]):
            out.append("%s: unknown key %r of a %s item" % (where, k, kind))
        if kind == "text":
            out.extend(_lines_problems(where, item["text"]))
        elif kind == "section":
            title, width = item["section"], item.get("width")
            if not isinstance(title, str) or not title or "\n" in title:
                out.append("%s: \"section\" must be a one-line title" % where)
            elif width is not None and (not isinstance(width, int) or isinstance(width, bool)
                                        or width - 12 - len(title) < 1):
                out.append("%s: \"width\" %r leaves no rule after the title %r" % (where, width, title))
        elif kind == "abi":
            abi_items += 1
            if item["abi"] != ABI_DEFINE:
                out.append("%s: \"abi\" must be %r" % (where, ABI_DEFINE))
        else:
            name = item["function"]
            if not isinstance(name, str) or not re.match(r"^mojolearn_\w+$", name):
                out.append("%s: \"function\" must be a mojolearn_ name" % where)
                continue
            where = "%s (%s)" % (where, name)
            if name in seen:
                out.append("%s: named twice (item %d first)" % (where, seen[name]))
                continue
            seen[name] = i
            if name in internal:
                out.append("%s: an INTERNAL entry (tools/ops/check_capi_header.py INTERNAL_EXPORTS): it must stay "
                           "out of the header" % where)
            elif name not in exports:
                out.append("%s: %s does not @export it" % (where, LIBRARY))
            out.extend(function_problems(item, where, exports))
    if abi_items != 1:
        out.append("%s: %d \"abi\" items; the header defines %s once" % (DATA, abi_items, ABI_DEFINE))
    for name in exports:
        if name not in seen and name not in internal:
            out.append("%s:%d exports %s, which %s has no \"function\" item for" % (LIBRARY, exports[name]["line"],
                                                                                    name, DATA))
    return out


def prototype(item):
    """The prototype lines of one function item."""
    head = "int64_t %s(" % item["function"]
    args = item["args"]
    if not args:
        return [head + "void);"]
    indent = " " * item.get("indent", len(head))
    lines = []
    for k, decls in enumerate(args):
        lines.append((head if k == 0 else indent) + ", ".join(decls) + (");" if k == len(args) - 1 else ","))
    return lines


def render(data):
    """The header text of a data file without problems."""
    out = [SPDX_LINE] + list(GENERATED_LINES)
    for item in data["items"]:
        if "text" in item:
            out.extend(item["text"])
        elif "section" in item:
            title = item["section"]
            if "width" in item:
                out.append("/* ---- %s %s */" % (title, "-" * (item["width"] - 12 - len(title))))
            else:
                out.append("/* ---- %s */" % title)
        elif "abi" in item:
            out.append("#define %s %d" % (ABI_DEFINE, data["abi_version"]))
        else:
            out.extend(item.get("doc", []))
            out.extend(prototype(item))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare only; rc 1 on any difference or problem")
    ap.add_argument("--root", default=None, help="the checkout (default: this tool's own)")
    args = ap.parse_args(argv)
    src = (Path(args.root) if args.root else REPO) / "src"
    problems = []
    try:
        library = (src / LIBRARY).read_text(encoding="utf-8")
    except OSError as e:
        print("gen_core_header: cannot read %s: %s" % (LIBRARY, e))
        return 1
    try:
        data = json.loads((src / DATA).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print("gen_core_header: cannot read %s: %s" % (DATA, e))
        return 1
    exports, problems = parse_exports(library)
    problems += data_problems(data, exports, internal_exports())
    for p in problems:
        print("CORE_HEADER %s" % p)
    if problems:
        # the summary line tools/ops/merge_checks.sh reads (`schema`): a header that cannot be made counts as differing
        functions = sum(1 for item in data.get("items", []) if isinstance(item, dict) and "function" in item) \
            if isinstance(data, dict) and isinstance(data.get("items"), list) else 0
        print("gen_core_header: %d functions, %d problems, 1 files differ (%s not written)" % (
            functions, len(problems), HEADER))
        return 1
    text = render(data)
    path = src / HEADER
    old = path.read_text(encoding="utf-8") if path.exists() else None
    differ = 0
    if old != text:
        if args.check:
            print("CORE_HEADER %s differs from %s and %s: run python3 tools/ops/gen_core_header.py" % (
                HEADER, DATA, LIBRARY))
            differ = 1
        else:
            path.write_text(text, encoding="utf-8")
            print("gen_core_header: wrote %s" % HEADER)
    functions = sum(1 for item in data["items"] if "function" in item)
    print("gen_core_header: %d functions, %d problems, %d files differ" % (functions, len(problems), differ))
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
