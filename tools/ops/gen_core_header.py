#!/usr/bin/env python3
"""THE CORE HEADER GENERATOR (lane w141, 2026-12-14; Andrew: "generate ... mojolearn_core.h from the schema"; each
public function written once, beside its Mojo definition: Andrew, 2026-12-14, "header from the Mojo source").

capi/mojolearn_core.h, the flat C interface of the core library, is GENERATED (as capi/mojolearn_estimators.h and
capi/mojolearn_functions.h are) and is never edited by hand. Its inputs:

    capi/mojolearn_core_capi.mojo     the library root: every `@export def mojolearn_<name>(...) abi("C") -> Int` gives a
                                      function's name and its arguments' names and count, and THE C BLOCK directly above
                                      its `@export` gives the function's C documentation and prototype (below)
    capi/mojolearn_core.h.in          the header's text around its functions (the opening comment, the #defines, the
                                      structs, the section lines) and where each function goes (below)
    capi/capi_abi.mojo                CAPI_ABI_VERSION, written as MOJOLEARN_CORE_ABI_VERSION

so a function is written once (its C text beside its Mojo definition), and the header can never declare a function the
library does not export, miss one it does, or disagree with it on an argument's count or name. (The paths are
import-root-relative: the files are under src/.)

    python3 tools/ops/gen_core_header.py            write capi/mojolearn_core.h
    python3 tools/ops/gen_core_header.py --check    rc 1 when the header on disk differs from what the inputs give, or an
                                                    input breaks a rule below

THE C BLOCK (the grammar, exactly). The lines directly above an `@export` line (no blank line between) that start with
`#|` are the export's C block, read top to bottom:

    #| <text>                    one line of the header, <text> as it is (everything after "#| "); "#|" alone: an empty
                                 line. The lines before the prototype are the function's documentation, written as they
                                 are; the prototype is the first line that starts `int64_t mojolearn_<name>(` and every
                                 line after it: `int64_t <name>(<decl>, <decl>, ...,` then continuation lines of
                                 `<indent><decl>, ...,` (one indent for all of them), the last ending `);`; no argument
                                 is `(void);`. A declaration is `<C type> <name>` and holds no comma.
    #|@renamed <k> <c> <export>  not written: argument k (0-based) is named <c> in C and <export> in the Mojo export
                                 (all three must still hold, or the entry is stale)

THE TEMPLATE (capi/mojolearn_core.h.in). Each line is written as it is after the header's SPDX and GENERATED lines,
except a line starting with `@`: `@# ...` a note of the template (not written), `@abi` the line
`#define MOJOLEARN_CORE_ABI_VERSION <n>`, `@function <name>` the C block of the export <name> (documentation, then
prototype). Any other `@` line is refused. A define whose number a Mojo constant gives is written
`#define MOJOLEARN_<N> @mojo` (its spacing and comment as the header shows them): the generator writes the value of the
constant tools/ops/check_capi_header.py `mirror` names for it (the one table of which define mirrors which constant,
read from that check's SOURCES files) in the mark's place, so a constant is typed once, in Mojo. A `@mojo` define that
mirrors no constant, or whose constant is not a decimal `comptime <name> = <n>`, is refused, and so is a define that
types the number of a constant it mirrors. The defines with no Mojo constant stay typed (2026-12-15: the include
guard MOJOLEARN_CORE_H, the macro MOJOLEARN_X_STEPS(t), MOJOLEARN_NONE_NAN_BITS (a hex word; the core's
SCHEMA_NONE_NAN_BITS is a UInt64 expression), MOJOLEARN_HAS_CORE_PARAMS and MOJOLEARN_SHAPE_MAX; lane w691:
MOJOLEARN_DLPACK_INFO_WORDS deleted with mojolearn_dlpack_describe).

THE MODEL (`model`): what the inputs give, in the form the adapter generators read (adapter_templates/r_glue.py
`api_header` / `core_functions`, lean_template.py `core_header`): {"abi_version": n, "items": [...]} with each item
{"text": [line, ...]}, {"abi": "MOJOLEARN_CORE_ABI_VERSION"} or {"function": name, "args": [[decl, ...], ...] (one list
per prototype line), "doc": [line, ...] (when it has one), "indent": n (when the continuation lines are not under the
first argument), "renamed": [{"position", "c", "export"}, ...] (when an argument is named otherwise)}; `render` writes the
header from it.

THE RULES (each break is one problem line; every problem is collected before the run stops): a public export without a
C block, a C block over an INTERNAL export (tools/ops/check_capi_header.py INTERNAL_EXPORTS, which never enters the
header), a `#|` line that is no export's block, a block line of another form, a block without a prototype or whose
prototype names another function or is not in the one layout above; a template `@function` line naming a function the
library does not @export, an internal one or one named twice, a public export the template does not place, an `@abi`
line other than once, an unknown `@` line; an argument count other than the export's; an argument name other than the
export's at a position no `@renamed` line names, or a `@renamed` line whose position, C name or export name no longer
holds; an export whose argument or return is of a Mojo type other than Int; an `@export` (at any line start, with
arguments or not) that is not `@export` over `def mojolearn_<name>(...) abi("C") -> Int:`; a C argument passed by value
that is not int64_t (a Mojo Int is one 64-bit integer word: it is a pointer or an int64_t, never a double or a narrower
integer); a template or documentation line that declares a `mojolearn_` function, names `mojolearn_<name>(` outside a
comment line, or defines MOJOLEARN_CORE_ABI_VERSION itself (those lines come from their blocks and the `@abi` line).

What reads the header is unchanged by its being generated: tools/ops/check_capi_header.py (the defines against the Mojo
constants, the internal entries and the required entries), tools/ops/gen_stand_in.py, tools/ops/capi_build.sh and
capi_split.py (the exported symbol list), the adapter templates of tools/ops/gen_adapters.py (their C declarations, from
`model`), the C test programs under capi/tests/. Run this generator before tools/ops/gen_adapters.py.

Three input files, the Mojo constant sources of check_capi_header.py and one output file: serial by nature (a single
unit, well under a second).
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIBRARY = "capi/mojolearn_core_capi.mojo"
TEMPLATE = "capi/mojolearn_core.h.in"
ABI_SOURCE = "capi/capi_abi.mojo"
HEADER = "capi/mojolearn_core.h"

#: the lines after the SPDX line: what the header is made from (the convention of capi/mojolearn_estimators.h)
GENERATED_LINES = (" * GENERATED by tools/ops/gen_core_header.py from capi/mojolearn_core.h.in and the `#|` C blocks of the",
                   " * @export functions of capi/mojolearn_core_capi.mojo; do not edit.")
SPDX_LINE = "/* SPDX-License-Identifier: Apache-2.0"
ABI_DEFINE = "MOJOLEARN_CORE_ABI_VERSION"
ABI_RE = re.compile(r"^comptime[ \t]+CAPI_ABI_VERSION[ \t]*=[ \t]*(\d+)[ \t]*$", re.M)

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
#: a C block line, and its two forms
BLOCK_MARK = "#|"
RENAMED_RE = re.compile(r"^#\|@renamed[ \t]+(\d+)[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]*$")
#: a C declaration: its type, then its name
C_DECL_RE = re.compile(r"^(.*?)([A-Za-z_]\w*)$")
#: the C types a declaration may have: a base type, then pointer levels, each optionally const
C_TYPE_RE = re.compile(r"^(?:const )?[A-Za-z_]\w*(?: ?\*(?:const )?)*$")
#: lines no template or documentation line may hold (they come from their blocks)
PROTO_LINE_RE = re.compile(r"^\s*int64_t\s+mojolearn_\w+\s*\(")
#: audit w14xa (2026-12-14): a `mojolearn_<name>(` outside a comment line in a template or documentation line is a
#: declaration of some other form (another return type, the name on a line of its own) that the export comparison would
#: not see: the header's only such lines are the prototypes. A comment line starts with /*, * or //.
CODE_CALL_RE = re.compile(r"\bmojolearn_\w+\s*\(")
COMMENT_LINE_RE = re.compile(r"^\s*(?:/\*|\*|//)")
ABI_LINE_RE = re.compile(r"^\s*#\s*define\s+%s\b" % ABI_DEFINE)
FUNCTION_LINE_RE = re.compile(r"^@function[ \t]+(mojolearn_\w+)[ \t]*$")
#: THE `@mojo` DEFINES (2026-12-15): a template define whose number is a Mojo constant's holds this mark in the
#: number's place; the generator writes the constant's value there (`define_line`)
MOJO_MARK = "@mojo"
MOJO_DEFINE_RE = re.compile(r"^(#define[ \t]+(MOJOLEARN_\w+)[ \t]+)@mojo(?!\w)(.*)$")
#: a template define that types a decimal number (then spaces, a comment or nothing)
TYPED_DEFINE_RE = re.compile(r"^#define[ \t]+(MOJOLEARN_\w+)[ \t]+-?\d+(?:[ \t].*)?$")


_CHECK = []


def _check_module():
    """tools/ops/check_capi_header.py, loaded once (its INTERNAL_EXPORTS, SOURCES, `comptimes` and `mirror`)."""
    if not _CHECK:
        spec = importlib.util.spec_from_file_location("check_capi_header", Path(__file__).resolve().parent /
                                                      "check_capi_header.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CHECK.append(module)
    return _CHECK[0]


def internal_exports():
    """tools/ops/check_capi_header.py INTERNAL_EXPORTS: the library's internal entries (never in the header). One list,
    read from that check (it defines it beside the rule that keeps them out of the header and the manifest)."""
    return dict(_check_module().INTERNAL_EXPORTS)


def mojo_constants(src):
    """`resolve` for THE `@mojo` DEFINES: `resolve(define)` is None when the header define mirrors no Mojo
    constant (check_capi_header.py `mirror`), its value (an int) when it does, or a problem text when the constant it
    mirrors is not a decimal `comptime <name> = <n>` of its source, or that source cannot be read. The sources are
    check_capi_header.py SOURCES under `src`, each read once; one that cannot be read is a problem only for a define
    that needs it (a temporary checkout of the tests holds none)."""
    check = _check_module()
    values, unread = {}, {}
    for key, rel in check.SOURCES.items():
        try:
            if key == "families":
                # lane w622 moved the family count and every new family into leaves beside the record
                # (core/member_family_count.mojo, core/member_family_<name>.mojo): read them as check_capi_header.py
                # does, through the one reader (tools/ops/member_leaves.py), the record first
                import member_leaves
                values[key] = check.comptimes("\n".join(member_leaves.family_texts(Path(src) / rel)))
            elif key == "abi":
                # lane w1185: the member interface is several files (core/abi/), read through their one reader
                import abi_files
                values[key] = check.comptimes(abi_files.abi_text(src))
            elif key == "door":
                # audit w1185a: the door's layout words go with its input cast (core/member_host_cast.mojo) at the switch
                import abi_files
                values[key] = check.comptimes(abi_files.door_text(src))
            else:
                values[key] = check.comptimes((Path(src) / rel).read_text(encoding="utf-8"))
        except OSError as e:
            values[key] = {}
            unread[key] = str(e)

    def resolve(define):
        target = check.mirror(define, values)
        if target is None:
            return None
        key, name = target
        if key in unread:
            return "%s mirrors %s of %s, which cannot be read: %s" % (define, name, check.SOURCES[key], unread[key])
        if name not in values.get(key, {}):
            return "%s mirrors %s, which %s does not define as `comptime %s = <n>`" % (define, name, check.SOURCES[key],
                                                                                    name)
        return values[key][name]
    return resolve


def define_line(line, where, resolve):
    """(the template line as the header writes it, [problems]): a `#define MOJOLEARN_<N> @mojo` line with the value of
    the Mojo constant it mirrors in the mark's place (its spacing and comment kept); a define that types a number its
    Mojo constant gives is refused (a constant is typed once). `resolve` None (a caller with no Mojo sources): a `@mojo`
    line is a problem, a typed define is left as it is."""
    m = MOJO_DEFINE_RE.match(line)
    if m:
        value = resolve(m.group(2)) if resolve is not None else "no Mojo constants were read"
        if value is None:
            return line, ["%s: %s holds `%s` but mirrors no Mojo constant (tools/ops/check_capi_header.py `mojo_name`): "
                          "type its number, or name its constant there" % (where, m.group(2), MOJO_MARK)]
        if isinstance(value, str):
            return line, ["%s: %s" % (where, value)]
        return m.group(1) + str(value) + m.group(3), []
    t = TYPED_DEFINE_RE.match(line)
    if t and resolve is not None:
        if isinstance(resolve(t.group(1)), int):
            return line, ["%s: %s types its number, which a Mojo constant defines (tools/ops/check_capi_header.py "
                          "`mirror`): write `%s` in its place" % (where, t.group(1), MOJO_MARK)]
    return line, []


def parse_exports(text):
    """({name: {"args": [mojo argument names], "line": n, "block": [the C block's lines], "block_line": n}} in source
    order, [problems]) of the library root's text. "block" is [] for an export with no C block above it."""
    exports = {}
    problems = []
    lines = text.split("\n")
    in_block = set()
    for m in EXPORT_RE.finditer(text):
        name, arglist, ret = m.group(1), m.group(2), (m.group(3) or "").strip()
        at = text.count("\n", 0, m.start())  # the @export line, 0-based
        line = at + 1 + m.group(0).count("\n", 0, m.group(0).index("def"))  # the def line, past the decorators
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
        first = at
        while first > 0 and lines[first - 1].startswith(BLOCK_MARK):
            first -= 1
        in_block.update(range(first, at))
        exports[name] = {"args": names, "line": line, "block": lines[first:at], "block_line": first + 1}
    starts = {m.start() for m in EXPORT_RE.finditer(text)}
    for m in EXPORT_ANY_RE.finditer(text):
        if m.start() not in starts:
            name = m.group(1) or "(no def follows)"
            problems.append('%s:%d @export %s is not `@export` over `def mojolearn_<name>(...) abi("C") -> Int:`'
                            % (LIBRARY, text.count("\n", 0, m.end()) + 1, name))
    for k, raw in enumerate(lines):
        if raw.lstrip().startswith(BLOCK_MARK) and k not in in_block:
            problems.append("%s:%d a `#|` line that is no C block (the lines directly above an `@export` line, at "
                            "the line's start)" % (LIBRARY, k + 1))
    return exports, problems


def _lines_problems(where, lines):
    out = []
    for k, s in enumerate(lines):
        if PROTO_LINE_RE.match(s):
            out.append("%s line %d declares a function (%s): a function is a C block beside its export" % (
                where, k + 1, s))
        elif CODE_CALL_RE.search(s) and not COMMENT_LINE_RE.match(s):
            out.append("%s line %d names a mojolearn_ function outside a comment (%s): a declaration is a C block, "
                       "prose is a comment line" % (where, k + 1, s))
        elif ABI_LINE_RE.match(s):
            out.append("%s line %d defines %s: it is the `@abi` line, from %s CAPI_ABI_VERSION" % (
                where, k + 1, ABI_DEFINE, ABI_SOURCE))
    return out


def c_arg(decl):
    """(C type, name) of one C declaration, or None when it is not one."""
    m = C_DECL_RE.match(decl.strip()) if isinstance(decl, str) else None
    if not m or not m.group(1).strip():
        return None
    return m.group(1).strip(), m.group(2)


def block_item(name, block, where):
    """(the function item of export `name`'s C block, [problems]); the item is None when the block cannot give one."""
    doc, proto, renamed, out = [], [], [], []
    for k, raw in enumerate(block):
        at = "%s line %d" % (where, k + 1)
        r = RENAMED_RE.match(raw)
        if r:
            renamed.append({"position": int(r.group(1)), "c": r.group(2), "export": r.group(3)})
            continue
        if raw == BLOCK_MARK:
            content = ""
        elif raw.startswith(BLOCK_MARK + " "):
            content = raw[len(BLOCK_MARK) + 1:]
        else:
            out.append("%s: %r is neither `#| <text>` nor `#|@renamed <k> <c> <export>`" % (at, raw))
            continue
        if proto or PROTO_LINE_RE.match(content):
            proto.append(content)
        else:
            doc.append(content)
    head = "int64_t %s(" % name
    if not proto:
        return None, out + ["%s: the C block of %s has no prototype line `%s...);`" % (where, name, head)]
    if not proto[0].startswith(head):
        return None, out + ["%s: the prototype %r is not %s's (`%s...`)" % (where, proto[0], name, head)]
    item = {"function": name, "args": []}
    if not (len(proto) == 1 and proto[0] == head + "void);"):
        indent = None
        for j, line in enumerate(proto):
            seg = line[len(head):] if j == 0 else line
            if j > 0:
                stripped = seg.lstrip(" ")
                indent = len(seg) - len(stripped) if indent is None else indent
                seg = stripped
            end = ");" if j == len(proto) - 1 else ","
            if not seg.endswith(end):
                return None, out + ["%s: prototype line %d of %s does not end with %r" % (where, j + 1, name, end)]
            item["args"].append(seg[:-len(end)].split(", "))
        if indent is not None and indent != len(head):
            item["indent"] = indent
    if doc:
        item["doc"] = doc
    if renamed:
        item["renamed"] = renamed
    if prototype(item) != proto or any(not d or d != d.strip() for line in item["args"] for d in line):
        out.append("%s: the prototype of %s is not in the one layout (`%s<decl>, ...,` then one indent for every "
                   "continuation line, `, ` between declarations, `);` at the end)" % (where, name, head))
    return item, out


def function_problems(item, where, exports):
    """The problems of one function item against its export."""
    name = item["function"]
    out = []
    decls = [d for line in item["args"] for d in line]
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
    out.extend(_lines_problems("%s documentation" % where, item.get("doc", [])))
    # audit w14xa (2026-12-14): each renamed entry is exact ({"position": the 0-based argument, "c": its C name,
    # "export": the export's name there}); an entry whose position or either name no longer holds is refused (stale),
    # and so is a position named twice or an entry for two equal names
    entries = {}
    for r in item.get("renamed", []):
        if r["position"] in entries:
            out.append("%s: `@renamed` names argument %d twice" % (where, r["position"]))
        elif r["c"] == r["export"]:
            out.append("%s: `@renamed` argument %d maps %s to itself" % (where, r["position"], r["c"]))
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
            out.append("%s: `@renamed` argument %d is %s -> %s, the declaration and its export (%s) say %s -> %s: "
                       "stale" % (where, position, r["c"], r["export"], at, cname, mname))
        elif r is None and cname != mname:
            out.append("%s: argument %d %s is %s in its export (%s); name it so, or add the line "
                       "`#|@renamed %d %s %s`" % (where, position, cname, mname, at, position, cname, mname))
    for position in sorted(entries):
        out.append("%s: `@renamed` names argument %d, which %s does not have: stale" % (where, position, name))
    return out


def build(library, template, abi_text, internal, resolve=None):
    """(the model, [problems]) of the three inputs' texts (module note: THE MODEL, THE RULES); `resolve` the Mojo
    constants of the `@mojo` defines (`mojo_constants`), None for a caller with no Mojo sources."""
    exports, problems = parse_exports(library)
    abi = ABI_RE.search(abi_text or "")
    if not abi:
        problems.append("%s: no `comptime CAPI_ABI_VERSION = <n>` line" % ABI_SOURCE)
    items, placed, abi_lines = [], {}, 0
    for k, line in enumerate(template.split("\n")):
        where = "%s:%d" % (TEMPLATE, k + 1)
        if not line.startswith("@"):
            line, found = define_line(line, where, resolve)
            problems.extend(found)
            problems.extend(_lines_problems(where, [line]))
            if items and "text" in items[-1]:
                items[-1]["text"].append(line)
            else:
                items.append({"text": [line]})
            continue
        if line.startswith("@#"):
            continue
        if line.rstrip() == "@abi":
            abi_lines += 1
            items.append({"abi": ABI_DEFINE})
            continue
        f = FUNCTION_LINE_RE.match(line)
        if not f:
            problems.append("%s: %r is no template line (`@# ...`, `@abi` or `@function <name>`)" % (where, line))
            continue
        name = f.group(1)
        if name in placed:
            problems.append("%s: @function %s twice (line %d first)" % (where, name, placed[name]))
            continue
        placed[name] = k + 1
        if name in internal:
            problems.append("%s: %s is an INTERNAL entry (tools/ops/check_capi_header.py INTERNAL_EXPORTS): it stays "
                            "out of the header" % (where, name))
            continue
        if name not in exports:
            problems.append("%s: %s does not @export %s" % (where, LIBRARY, name))
            continue
        export = exports[name]
        block_where = "%s:%d (%s)" % (LIBRARY, export["block_line"], name)
        if not export["block"]:
            problems.append("%s:%d exports %s with no C block (`#|` lines) directly above its @export" % (
                LIBRARY, export["line"], name))
            continue
        item, found = block_item(name, export["block"], block_where)
        problems.extend(found)
        if item is not None:
            problems.extend(function_problems(item, block_where, exports))
            items.append(item)
    # the template's last line is the empty text after the file's final newline: render adds that newline itself
    if items and "text" in items[-1] and items[-1]["text"][-1] == "":
        items[-1]["text"].pop()
        if not items[-1]["text"]:
            items.pop()
    if abi_lines != 1:
        problems.append("%s: %d `@abi` lines; the header defines %s once" % (TEMPLATE, abi_lines, ABI_DEFINE))
    for name, export in exports.items():
        if name in internal:
            if export["block"]:
                problems.append("%s:%d a C block over the INTERNAL entry %s (it never enters the header)" % (
                    LIBRARY, export["block_line"], name))
        elif name not in placed:
            problems.append("%s:%d exports %s, which %s has no `@function %s` line for" % (
                LIBRARY, export["line"], name, TEMPLATE, name))
    return {"abi_version": int(abi.group(1)) if abi else 0, "items": items}, problems


def model(src=None):
    """(the model, [problems]) of the checkout's inputs (src: its src/ directory; default this tool's own). The adapter
    generators read the header's constants, types and C declarations from this (one reader of the inputs)."""
    src = Path(src) if src else REPO / "src"
    texts = {}
    for key, rel in (("library", LIBRARY), ("template", TEMPLATE), ("abi", ABI_SOURCE)):
        try:
            texts[key] = (src / rel).read_text(encoding="utf-8")
        except OSError as e:
            return {"abi_version": 0, "items": []}, ["gen_core_header: cannot read %s: %s" % (rel, e)]
    return build(texts["library"], texts["template"], texts["abi"], internal_exports(), mojo_constants(src))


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
    """The header text of a model without problems."""
    out = [SPDX_LINE] + list(GENERATED_LINES)
    for item in data["items"]:
        if "text" in item:
            out.extend(item["text"])
        elif "abi" in item:
            out.append("#define %s %d" % (ABI_DEFINE, data["abi_version"]))
        else:
            out.extend(item.get("doc", []))
            out.extend(prototype(item))
    return "\n".join(out) + "\n"


# ---- the catalog's view of an operation in C (adapter_templates/views.py) --------------------------------------------
#
# C has no function of an operation's own: every operation is reached BY NAME through the few functions below, whose
# argument lists are read from the header's model, so a view gives each one exactly the arguments the header declares.

#: what holds for every operation in C (views.WORDS): data for the catalog and the language's page
VIEW = {
    "import": '#include "mojolearn_core.h"',
    "arrays": {
        "dense": "a pointer with its rows and columns (or rank and shape) and a MOJOLEARN_DTYPE_* word, row after row unless "
                 "the word carries MOJOLEARN_LAYOUT_COLUMN_MAJOR",
        "sparse": "a pointer to a mojolearn_sparse, the dtype word carrying MOJOLEARN_LAYOUT_SPARSE",
        "table": "a pointer to a mojolearn_table, the dtype word MOJOLEARN_X_TABLE",
        "text": "the texts back to back, each ended by a NUL, as MOJOLEARN_DTYPE_TEXT", "absent": "NULL and 0"},
    "settings": "by name in parallel arrays, a place a value: keys (keywords in a method's call) holds the names, kinds a "
                "MOJOLEARN_VALUE_* word each, and the value is in numbers, integers, texts, tuples or handles, as its kind "
                "says; array_keys names the arrays likewise; one left out takes the default",
    "answers": "the outputs are the named fields of `result`: mojolearn_result_shape gives one's extents and "
               "mojolearn_result_get copies it",
    "errors": "a return that is neither 0 nor MOJOLEARN_NOTICED (a success that left a warning); "
              "mojolearn_core_last_error(text, sizeof text) then gives the message, beginning with its class (ValueError, "
              "TypeError, ...), and mojolearn_core_last_error_result(&refusal) a result whose text fields are the stable "
              "code, \"error\" (INVALID_ARGUMENT, NOT_FITTED, ...), and the argument it is about, \"argument\"",
    "lifetime": "the caller owns the model and frees it with mojolearn_member_free(family, model), and each result with "
                "mojolearn_result_free(result); an array is read during the call only",
    "function_lifetime": "the caller frees the result with mojolearn_result_free(result); an array is read during the call "
                         "only",
    "comment": "/* %s */", "make": "%s",
    "run": "int64_t fitted = %s;\nif (fitted != 0 && fitted != MOJOLEARN_NOTICED) fail();",
    "keep": "int64_t status = %s;\nif (status != 0 && status != MOJOLEARN_NOTICED) fail();",
}
_VIEW_ITEMS = {}


def _c_call(function, given):
    """The C call of the header's `function` with `given` {argument name: text}: every other argument absent (NULL for a
    pointer, 0 for a word). An argument the header does not declare is refused."""
    if not _VIEW_ITEMS:
        data, found = model()
        if found:
            raise ValueError("gen_core_header: the header's inputs have problems: %s" % "; ".join(found[:5]))
        _VIEW_ITEMS.update((item["function"], item) for item in data["items"] if "function" in item)
    declared = [c_arg(d) for line in _VIEW_ITEMS[function]["args"] for d in line]
    unknown = sorted(set(given) - {name for _kind, name in declared})
    if unknown:
        raise ValueError("gen_core_header: %s has no argument %s" % (function, ", ".join(unknown)))
    return "%s(%s)" % (function, ", ".join(given.get(name, "NULL" if "*" in kind else "0") for kind, name in declared))


def view_entries(plans):
    """The catalog entries the C interface serves (views.entries): every estimator, method and function the core routes."""
    from adapter_templates import plan, views
    estimators, left = plan.offered_plans(plans["estimators"])
    functions = {f["path"]: f for f in plans["functions"] if not f["c_pending"]}
    return views.entries(plans, {e["name"]: e for e in estimators}, functions, left,
                         objects=views.object_rows(list(functions.values())))


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS)."""
    from adapter_templates import views
    p, include = entry["plan"], VIEW["import"]
    if entry["kind"] == "object":
        # C has no object: its fit and its methods are functions, called by their paths with what the object would hold
        def of(f):
            made = describe_view({"kind": "function", "path": f["path"], "plan": f, "left": []})
            return made["calls"]["call"], made["signatures"]["call"], made["returns"]["call"]
        call, said, _answer = of(p["fit"]) if p["fit"] else (None, "no call: C holds nothing", None)
        construct = "int64_t function = 0, result = 0;\n" + ("if (%s) fail();" % call if call else (
            "/* nothing to make: each call below takes what the object holds as its arrays and values */"))
        return views.object_view(entry, include, construct, said, [
            (m["name"],) + of(m["function"]) for m in entry["class"]["kind"]["methods"]])

    def values(params, count, needs=()):
        # the named values a call must give: parallel arrays, one place per value (MOJOLEARN_VALUE_* says which is read)
        wanted = [q for q in params if (q["required"] or q["name"] in needs) and not q["dst_of"]
                  and q["reading"] not in ("held_arrays", "named_arrays") and not q["array_block"]]
        if not wanted:
            return {}, []
        words = {count: str(len(wanted)), "kinds": "kinds", "numbers": "numbers", "integers": "integers",
                 "texts": "texts", "tuples": "tuples"}
        if any(set(q["value"].split("|")) & {"estimator", "estimator_list", "tree", "bytes"} for q in wanted):
            words["handles"] = "handles"
        return words, [q["name"] for q in wanted]

    def block(names, dtypes="array_dtypes"):
        return {"n_arrays": str(len(names)), "array_keys": "array_keys", "arrays": "arrays", "ranks": "ranks",
                "shapes": "shapes", dtypes: dtypes} if names else {}

    def table(name, names):
        return ["const char *%s[] = {%s};" % (name, ", ".join('"%s"' % n for n in names))] if names else []

    def signature(function, keywords, arrays):
        return "%s, as mojolearn_core.h declares it; keywords: %s; arrays: %s" % (
            function, ", ".join(keywords) or "none", ", ".join(arrays) or "none")

    if entry["kind"] == "function":
        needs = views.function_needs(p)
        words, names = values(p["params"], "n", needs)
        arrays = [a["name"] for a in p["arrays"] if (not a["optional"] or a["name"] in needs) and not a["part_of"]
                  and not a["adapter_filled"]]
        given = dict(words, function="function", result="&result", **block(arrays, "dtypes"))
        if names:
            given["keys"] = "keys"
        call = "%s || %s" % (_c_call("mojolearn_function_find", {"name": '"%s"' % p["path"], "function": "&function"}),
                             _c_call("mojolearn_function_call", given))
        construct = ["int64_t function = 0, result = 0;"] + table("keys", names) + table("array_keys", arrays)
        return views.view(entry, include, "\n".join(construct), calls={"call": call},
                          signatures={"call": signature("mojolearn_function_call", [q["name"] for q in p["params"]],
                                                        [a["name"] for a in p["arrays"]])},
                          returns={"call": "0, or nonzero for a refusal; in *result: " + views.function_answer_words(p)})
    words, names = values(p["params"], "n")
    held = [q["name"] for q in p["params"] if q["reading"] in ("held_arrays", "named_arrays")]
    if p["construct_input"] and p["construct_input"] != "data":
        held.append(p["construct_input"])
    given = dict(words, name='"%s"' % p["name"], family="&family", state="&model", **block(held))
    if names:
        given["keys"] = "keys"
    if p["construct_input"] == "data":
        given.update(x="data", rows="rows", cols="cols", x_dtype="MOJOLEARN_DTYPE_F32")
    maker = ("mojolearn_estimator_new_with_block" if held or p["construct_input"] else
             "mojolearn_estimator_new_with_handles" if "handles" in words else "mojolearn_estimator_new_named")
    construct = ["int64_t family = 0, model = 0, result = 0;"] + table("keys", names) + table("array_keys", held)
    construct.append("if (%s) fail();" % _c_call(maker, given))
    calls, signatures, returns = {}, {"construct": signature(maker, [q["name"] for q in p["params"]], held)}, {}
    for shown, m in views.shown_methods(p):
        if m["constructor_fit"]:
            continue
        inputs = {i["name"] for i in m["inputs"] if i["name"] and views.needed(m, i["name"])}
        words, names = values(m["params"], "n_keywords", m.get("python_required") or ())
        arrays = [a["name"] for a in m["arrays"] if views.needed(m, a["name"])]
        given = dict(words, family="family", state="model", op="MOJOLEARN_OP_%s" % m["op"], **block(arrays))
        if names:
            given["keywords"] = "keywords"
        if "X" in inputs and not m["ragged"]:
            given.update(x="X", rows="rows", cols="cols", x_dtype="MOJOLEARN_DTYPE_F32")
        if "y" in inputs and not m["ragged"]:
            given.update(y="y", y_rows="rows", y_cols="1", y_dtype="MOJOLEARN_DTYPE_F32")
        fits = m["output_form"] == "self"
        if not fits:
            given["result"] = "&result"
        # (the flags' query field: a fit's is the operation it also writes, as it is; a query method's is its word + 1)
        if m["fit_output"]:
            given["flags"] = "MOJOLEARN_OP_%s" % m["fit_output"]
        elif m["query"] is not None:
            given["flags"] = str(m["query"] + 1)
        calls[shown] = _c_call("mojolearn_member_call_named", given)
        signatures[shown] = signature("mojolearn_member_call_named", [q["name"] for q in m["params"]],
                                      [a["name"] for a in m["arrays"]])
        returns[shown] = "0, or nonzero for a refusal" + ("" if fits else "; in *result: " + views.answer_words(m))
    return views.view(entry, include, "\n".join(construct), calls, signatures, returns)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare only; rc 1 on any difference or problem")
    ap.add_argument("--root", default=None, help="the checkout (default: this tool's own)")
    args = ap.parse_args(argv)
    src = (Path(args.root) if args.root else REPO) / "src"
    data, problems = model(src)
    functions = sum(1 for item in data["items"] if "function" in item)
    for p in problems:
        print("CORE_HEADER %s" % p)
    if problems:
        # the summary line tools/ops/merge_checks.sh reads (`schema`): a header that cannot be made counts as differing
        print("gen_core_header: %d functions, %d problems, 1 files differ (%s not written)" % (
            functions, len(problems), HEADER))
        return 1
    text = render(data)
    path = src / HEADER
    old = path.read_text(encoding="utf-8") if path.exists() else None
    differ = 0
    if old != text:
        if args.check:
            print("CORE_HEADER %s differs from %s, the C blocks of %s and %s: run python3 tools/ops/gen_core_header.py"
                  % (HEADER, TEMPLATE, LIBRARY, ABI_SOURCE))
            differ = 1
        else:
            path.write_text(text, encoding="utf-8")
            print("gen_core_header: wrote %s" % HEADER)
    print("gen_core_header: %d functions, %d problems, %d files differ" % (functions, len(problems), differ))
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
