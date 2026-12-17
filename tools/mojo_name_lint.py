#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""MOJO NAME LINT: the compile errors a reading of the source can find, before a box round finds them.

    python3 tools/mojo_name_lint.py [--root DIR] [--changed-since SHA] [--rule RULE ...]

WHY (lane w45-name-lint, 2026-12-13; Andrew: "would smoke checks or script checks to see if we are going to have compile
errors in advance help us?"). Lanes do not compile, so a name that does not resolve shows only on the box, a whole round
each time. On 2026-12-12 svm/kernel_svm_member.mojo used MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,
member_is_handoff and member_handoff_enter without importing them (two box rounds), meta_admit_search.mojo called a
raising function from a function without `raises`, tests/native/parity_c_common.mojo redeclared an argument with `var`,
and a parameter was named a reserved word. Pure Python, standard library only, no Mojo toolchain.

SOURCES. The tracked .mojo files under src/ and tests/native/. Imports resolve against the import roots src/ (`core.x`
is src/core/x.mojo) and tests/ (`native.x` is tests/native/x.mojo), relative imports against the importing file's
package, the split build's front overlay (tools/ops/capi_units.json "front"."overlay": a module the overlay replaces
answers the names of both files) and the modules a build writes into its stage itself (GENERATED_PREFIXES: any name).
A module under `std.` or `max.`, or whose first component is no directory of an import root, is external: any name.

RULES (each finding is `<path>:<line> <rule> <name>`; the path is import-root-relative under src/, as the other lints):
  unknown-name    an identifier, at any position but after a dot, a decorator's `@` or a keyword argument's `name=`,
                  that the file neither binds (a parameter, a local, a field, a definition, an import, a capture) nor
                  imports, and that some module of the repository defines at its top level (the names the
                  repository does not define are the prelude's: never reported). Names of one or two characters and
                  the prelude names in BUILTINS are not reported.
  import-missing  `from M import x` where M is a repository module that neither defines x at its top level nor
                  imports it (re-exports are followed one level) nor has a submodule x; or M itself (a module of a
                  repository package) does not exist.
  RULES OF AGENTS.md PART 6 that a reading can check: reserved-name, default-call, var-redeclare, list-positional,
  list-literal-keyword, module-assert, main-imported, memcpy-keywords, sort-parameter, parameter-decorator,
  field-anyorigin, struct-param-unqualified (each described at its check below).
  raises          a function without `raises` that calls, outside a `try:` suite of its own, a function of the same
                  file or an imported one (one hop) whose every top-level definition of that name is `raises`, or a
                  stdlib form that raises (RAISING_STD).
  address-cycle   a function value taken (`var entry: NativeDescriptorCall = f`, `= f[P]`, `return f`,
                  `EntryRef(f, 0)` and every other whole argument or element, `bitcast[...](f)`, `UnsafePointer(to=f)`)
                  inside a function g that f reaches through the static call graph of the repository (bare calls of
                  top-level functions, resolved per file; exact, no search bound): the compiler refuses "a function
                  instantiation that recursively requires itself" (job 0102, 2026-12-12; job 0104).

CONSERVATIVE BY DESIGN (a gate needs zero false positives and nothing here is compiled): when a reading cannot be sure,
it does not report. The file's bindings are collected broadly (every binding form anywhere in the file counts for the
whole file), overloads raise only when every overload does, calls through a method or a value are not followed.

THE ALLOW LIST (tools/mojo_name_lint_allow.txt): `<path>:<rule>:<name>  # <reason>`, one per finding that is not an
error (the orchestrator tunes it against compiles). Unlisted findings fail; a line that matches nothing is STALE and
fails (in a full run; --changed-since reads stale lines of the changed files only); a line without a reason is
malformed and fails.

PARALLEL PLAN. Reading and parsing are per file, split across os.cpu_count() worker processes (each worker reads its
own files). The cross-file judgement (the import index, the name index, the call graph) is one pass over the parsed
summaries in the main process: set lookups over the joined index, seconds, and it needs every file's summary at once.
"""
import argparse
import bisect
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from identity_math_lint import import_rel  # noqa: E402  (src/ files named import-root-relative, as every lint)
from check_single_closure import BUILD_GENERATED  # noqa: E402  (modules the single build writes into its stage)
from bincache import EXTERNAL_TOP  # noqa: E402  (the toolchain's top-level modules, as the stage's import walk reads them)

ALLOW = "tools/mojo_name_lint_allow.txt"
UNITS_JSON = "tools/ops/capi_units.json"
#: the import roots (src/ is the Mojo import root; tests/native/ imports as `native.x`)
IMPORT_ROOTS = ("src/", "tests/")
SCOPE = ("src/", "tests/native/")
#: modules a build writes into its stage, never committed: core.split_unit_names, core.split_unit_map_families,
#: core.split_unit_map_tables and core.split_hooks_* by the split build (tools/ops/capi_split.py STAGE_GENERATED), the
#: rest by the single build (check_single_closure.py). core.split_unit_map itself was removed (lane w55-layers): an
#: import of it is a missing module here, as it is at staging
GENERATED_PREFIXES = ("core.split_unit_map_", "core.split_unit_names", "core.split_hooks_") + tuple(BUILD_GENERATED)
#: a module whose first component is one of these is the toolchain's: any name (std., max., and the unprefixed
#: toolchain packages bincache.EXTERNAL_TOP lists: gpu, memory, layout, ...)
EXTERNAL_ROOTS = frozenset(EXTERNAL_TOP) | {"std", "max"}

#: words that are never a name of the program
KEYWORDS = frozenset("""
def struct trait comptime alias var ref let if elif else for while in not and or is return raise raises try except
finally with as pass break continue import from out mut owned deinit inout borrowed imm read self Self True False None
lambda yield async await global nonlocal del assert where fn capturing escaping match case
""".split())
#: prelude and stdlib names a repository module also defines at its top level (a file using them unimported means the
#: prelude's or its own std import), and the prelude's common names (not reported even if a module defines one later)
BUILTINS = frozenset("""
log sqrt pow exp isclose input clamp min max abs len range print round ceil floor swap rebind Span List Dict Optional
String Int UInt Bool SIMD Scalar Pointer UnsafePointer OwnedPointer ArcPointer Error Tuple Set InlineArray StringSlice
DType sort zip enumerate reversed hash ord chr bitcast iota align_up align_down divmod any all sum type_of origin_of
materialize Writer Writable Copyable Movable ImplicitlyCopyable Stringable Representable Sized Hashable Equatable
Comparable Defaultable Boolable Intable AnyType Variant Atomic Codepoint Byte Float16 Float32 Float64 BFloat16 Int8
Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 abort repr atol atof isinf isnan isfinite ascii main StaticString
StringLiteral IntLiteral FloatLiteral Deinitable Absable Powable Roundable Iterable Iterator KeyElement
""".split())
#: AGENTS.md part 6: `out` (an argument convention: `def f(out: Int)` is "expected argument name"), `read` (removed
#: convention, "'read' was removed; use 'imm'"), `fn` (removed keyword: the parser stops at the file), `match`, `case`
RESERVED = ("out", "read", "fn", "match", "case")
CONVENTIONS = ("mut", "out", "var", "owned", "deinit", "imm", "read", "inout", "borrowed", "ref")

_STRIP = re.compile(r'#[^\n]*'
                    r'|(?:(?<![\w])[rRbBfFuU]{1,2})?(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"'
                    r'|\'(?:\\.|[^\'\\\n])*\')'
                    r'|`[^`\n]*`')
_BRACKET = re.compile(r"[()\[\]{}\n]")
_HDR_TOK = re.compile(r"[:()\[\]{}]")
_HEADER = re.compile(r"^([ \t]*)(def|struct|trait)[ \t]+([A-Za-z_]\w*)")
_IDENT = re.compile(r"[A-Za-z_]\w*")
_BIND_OP = r"(?:=(?!=)|[-+*/%&|^@]=|//=|\*\*=|<<=|>>=|:=)"
#: a read of a name (an assignment target or a keyword argument is read here too: it is bound by _BINDS, so filtered)
_USE = re.compile(r"(?<![\w.@$])([A-Za-z_]\w*)(?!\w)")
_CALL = re.compile(r"(?<![\w.@$])([A-Za-z_]\w*)\s*(?:\[[^\[\]\n]*(?:\[[^\[\]\n]*\][^\[\]\n]*)*\])?\s*\(")
_PARAM = re.compile(r"^\s*(?:(" + "|".join(CONVENTIONS) + r")\b\s*(?:\[[^\]]*\]\s*)?(?=[A-Za-z_*]))?"
                    r"\*{0,2}\s*([A-Za-z_]\w*)\s*(:|=|$)")
#: the binding forms (broad: a binding the reading misses would be a false unknown-name)
_BINDS = (
    re.compile(r"\b(?:var|comptime|alias|ref|let)\s+\(?\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)"),
    re.compile(r"\bref\s*\[[^\]\n]*\]\s*([A-Za-z_]\w*)"),
    re.compile(r"\bfor\s+([^\n]*?)\s+in\b"),
    re.compile(r"\bas\s+([A-Za-z_]\w*)"),
    re.compile(r"\bexcept\s+([A-Za-z_]\w*)"),
    # an assignment target or a keyword argument; not the type of `x: T = v` (a type read, not a binding)
    re.compile(r"(?<![\w.])(?<!:)(?<!: )([A-Za-z_]\w*)\s*" + _BIND_OP),
    re.compile(r"^[ \t]*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)+)\s*=(?!=)", re.M),
    re.compile(r"^[ \t]*([A-Za-z_]\w*)\s*:(?!=)", re.M),
    re.compile(r"\b(?:comptime|alias)\s+\w+\s*\[([^\]=]*)\]"),  # a parametric comptime's parameters
    re.compile(r"\bdef\s*\(([^)\n]*)\)"),  # a function type's argument names
)
_TRY = re.compile(r"^[ \t]*try\s*:\s*$")
#: FUNCTION VALUES (address-cycle). A function's value is taken wherever its bare name is not called: the right side of
#: an assignment (`var e: T = f`, `route.entry = f`, `= f[P, Q]` a parametric instantiation, `= f if c else g`),
#: a `return f`, and a whole argument or element (`EntryRef(f, 0)`, `member_late_publish(KEY, f)`,
#: `prep_entry_address(f)`, `UnsafePointer(to=f)`, `bitcast[T](f)`, `api[f]`, `[f, g]`: after `(`, `[` or `,`, a keyword's
#: `name=` allowed, followed by `,`, `)` or `]`). Lane w50-tools (wave49-core-causes entry 3): the argument form is
#: how every route row takes an address (295 sites) and the old reading (an assignment alone on its line, `bitcast`,
#: `UnsafePointer(to=)`) saw none of them, so job 0104's ensemble_member_v2 cycle passed the lint.
_FN_PARAMS = r"(?:\s*\[[^\[\]\n]*(?:\[[^\[\]\n]*\][^\[\]\n]*)*\])?"
_FN_REF = re.compile(r"([A-Za-z_]\w*)" + _FN_PARAMS)
_TAKE_ASSIGN = re.compile(r"^[ \t]*(?:(?:var|comptime|alias|ref)\s+)?[A-Za-z_][\w.]*\s*(?::[^=\n]+)?=(?!=)\s*(.+?)\s*$")
_TAKE_RETURN = re.compile(r"^[ \t]*return\s+(.+?)\s*$")
_TAKE_TERNARY = re.compile(r"(.+?)\s+if\s+.+?\s+else\s+(.+)")
_TAKE_ARG = re.compile(r"[(\[,]\s*(?:[A-Za-z_]\w*\s*=(?!=)\s*)?([A-Za-z_]\w*)" + _FN_PARAMS + r"(?=\s*[,)\]])")


def _value_refs(value):
    """The bare names a right-hand value or a returned value is, alone or as either arm of `a if c else b`."""
    m = _TAKE_TERNARY.fullmatch(value)
    out = []
    for part in (m.groups() if m else (value,)):
        r = _FN_REF.fullmatch(part.strip())
        if r:
            out.append(r.group(1))
    return out
#: stdlib calls that raise, by their spelling: (pattern, label, the name a file could define for itself). The real case
#: (2026-12-12, job cpc1-0099): String(from_utf8=) in model_selection/meta_admit_search.mojo `_label_set`, no `raises`.
RAISING_STD = (
    (re.compile(r"(?<![\w.])String\s*\(\s*from_utf8\s*="), "String(from_utf8=)", "String"),
    (re.compile(r"(?<![\w.])atol\s*\("), "atol", "atol"),
    (re.compile(r"(?<![\w.])atof\s*\("), "atof", "atof"),
    (re.compile(r"(?<![\w.])DeviceContext\s*\("), "DeviceContext()", "DeviceContext"),
)
_TOP_DEF = re.compile(r"^(def|struct|trait|comptime|alias|var|fn)\s+([A-Za-z_]\w*)")


def strip(text):
    """`text` with comments removed, strings and docstrings blanked to `""` (their newlines kept) and backtick names
    replaced by `_bt`: line numbers and every other character position keep their meaning per line."""
    def blank(m):
        s = m.group(0)
        if s[0] == "#":
            return ""
        if s[0] == "`":
            return "_bt"
        return '""' + "\n" * s.count("\n")
    return _STRIP.sub(blank, text)


def _line_depths(code, n):
    """The bracket depth at the start of each line (a line with depth > 0 continues a statement)."""
    out, depth, line = [0] * n, 0, 0
    for m in _BRACKET.finditer(code):
        c = m.group(0)
        if c == "\n":
            line += 1
            if line < n:
                out[line] = depth
        elif c in "([{":
            depth += 1
        elif depth:
            depth -= 1
    return out


def _match_close(s, i):
    """The index of the bracket closing the one at s[i] (len(s) when unclosed)."""
    depth = 0
    for k in range(i, len(s)):
        c = s[k]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return k
    return len(s)


def _split_top(s, sep=","):
    """`s` split at `sep` outside brackets."""
    parts, depth, start = [], 0, 0
    for k, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(s[start:k])
            start = k + 1
    parts.append(s[start:])
    return [p for p in parts if p.strip()]


def _default(piece):
    """The default value's text of one parameter (after its top-level `=`), or None."""
    depth = 0
    for k, c in enumerate(piece):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "=" and depth == 0:
            prev = piece[k - 1] if k else ""
            nxt = piece[k + 1] if k + 1 < len(piece) else ""
            if nxt != "=" and prev not in "=<>!:":
                return piece[k + 1:].strip()
    return None


def _header_end(code, pos):
    """The position of the `:` ending the def / struct / trait header starting at `pos` (-1 if none)."""
    depth = 0
    for m in _HDR_TOK.finditer(code, pos):
        c = m.group(0)
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            return m.start()
    return -1


def _params(group):
    """[(convention, name, default)] of one bracket group of a header."""
    out = []
    for piece in _split_top(group or ""):
        m = _PARAM.match(piece)
        if m:
            out.append((m.group(1), m.group(2), _default(piece)))
    return out


def _signature(header, name_end):
    """(comptime params, runtime params, trailer, raises, captures) of a header text; params as `_params` gives."""
    s = header[name_end:].lstrip()
    cparams = rparams = ""
    if s.startswith("["):
        j = _match_close(s, 0)
        cparams, s = s[1:j], s[j + 1:].lstrip()
    if s.startswith("("):
        j = _match_close(s, 0)
        rparams, s = s[1:j], s[j + 1:]
    before_arrow = s.split("->")[0]
    captures = set()
    for m in re.finditer(r"\{([^}]*)\}", before_arrow):
        captures |= set(_IDENT.findall(m.group(1)))
    return _params(cparams), _params(rparams), s, bool(re.search(r"\braises\b", before_arrow)), captures


def module_of(path):
    """The dotted module a repository path imports as (None outside the import roots)."""
    for root in IMPORT_ROOTS:
        if path.startswith(root) and path.endswith(".mojo"):
            parts = path[len(root):-5].split("/")
            if parts[-1] == "__init__":
                parts = parts[:-1]
            return ".".join(parts)
    return None


def _absolute(dotted, path):
    """A relative import's module (`.x`, `..x`) made absolute against the importing file's package."""
    if not dotted.startswith("."):
        return dotted
    level = len(dotted) - len(dotted.lstrip("."))
    rest = dotted[level:]
    mod = module_of(path) or ""
    package = mod.split(".") if path.endswith("/__init__.mojo") else mod.split(".")[:-1]
    base = package[:len(package) - (level - 1)] if level > 1 else package
    return ".".join([p for p in base if p] + ([rest] if rest else []))


def parse(path, text):
    """One file's summary: its top-level names, imports, bindings, uses, functions (calls, raises, value takes) and the
    findings a single file decides (AGENTS.md part 6 rules). Plain data, so a worker process can return it."""
    code = strip(text)
    lines = code.split("\n")
    n = len(lines)
    offs = [0]
    for line in lines:
        offs.append(offs[-1] + len(line) + 1)
    depth = _line_depths(code, n)
    stmt = [depth[i] == 0 and lines[i].strip() != "" for i in range(n)]
    indent = [len(line) - len(line.lstrip()) for line in lines]

    def line_of(pos):
        return bisect.bisect_right(offs, pos) - 1

    info = {"path": path, "top": {}, "top_defs": {}, "imports": [], "mod_imports": [], "imp_map": {}, "star": False,
            "bound": set(), "uses": {}, "funcs": [], "local": [], "default_calls": [], "graph": {}, "takes": []}

    # IMPORTS (blanked from the text the uses and calls are read from)
    use_lines = list(lines)
    for i in range(n):
        if not stmt[i]:
            continue
        head = lines[i].lstrip()
        if not head.startswith(("from ", "import ")):
            continue
        j = i + 1
        while j < n and depth[j] > 0:
            j += 1
        text_i = " ".join(lines[i:j])
        for k in range(i, j):
            use_lines[k] = " " * len(lines[k])
        m = re.match(r"\s*from\s+(\.*[\w.]*)\s+import\s+(.*)", text_i, re.S)
        if m:
            mod = _absolute(m.group(1), path)
            for item in m.group(2).replace("(", " ").replace(")", " ").split(","):
                parts = re.split(r"\s+as\s+", item.strip())
                name = parts[0].strip()
                if name == "*":
                    info["star"] = True
                    continue
                alias = parts[1].strip() if len(parts) > 1 else name
                if _IDENT.fullmatch(name) and _IDENT.fullmatch(alias):
                    info["imports"].append((i + 1, mod, name, alias))
                    info["imp_map"][alias] = (mod, name)
                    info["bound"].add(alias)
            continue
        m = re.match(r"\s*import\s+(.*)", text_i, re.S)
        if m:
            for item in m.group(1).replace("(", " ").replace(")", " ").split(","):
                parts = re.split(r"\s+as\s+", item.strip())
                mod = parts[0].strip()
                if not mod:
                    continue
                alias = parts[1].strip() if len(parts) > 1 else mod.split(".")[0]
                info["mod_imports"].append((i + 1, _absolute(mod, path), alias))
                info["bound"].add(alias)
    use_code = "\n".join(use_lines)

    # TOP-LEVEL NAMES
    for i in range(n):
        if stmt[i] and indent[i] == 0:
            m = _TOP_DEF.match(use_lines[i])
            if m:
                info["top"].setdefault(m.group(2), m.group(1))

    # BLOCKS: every def / struct / trait with its header, body range, owner and parameters
    blocks = []
    def_owner = [None] * n
    struct_owner = [None] * n
    header_line = [False] * n
    for i in range(n):
        if not stmt[i]:
            continue
        m = _HEADER.match(use_lines[i])
        if not m:
            continue
        pos = offs[i] + m.start(2)
        colon = _header_end(use_code, pos)
        if colon < 0:
            continue
        header = use_code[pos:colon]
        hend = line_of(colon)
        ind = indent[i]
        inline = use_code[colon + 1:offs[hend + 1] - 1].strip() != "" if hend + 1 < len(offs) else False
        end = hend + 1
        if not inline:
            while end < n and not (stmt[end] and indent[end] <= ind):
                end += 1
        cparams, rparams, _trailer, raises, captures = _signature(header, m.end(3) - m.start(2))
        if m.group(2) != "def":
            rparams = []  # a struct's or trait's `(...)` lists the traits it conforms to, not parameters
        b = {"id": len(blocks), "kind": m.group(2), "name": m.group(3), "line": i, "hend": hend, "end": end,
             "indent": ind, "cparams": cparams, "rparams": rparams, "raises": raises, "parent": def_owner[i],
             "struct": struct_owner[i], "locals": set(), "calls_all": set(), "calls_free": []}
        blocks.append(b)
        info["bound"].add(b["name"])
        for _c, name, _d in cparams + rparams:
            info["bound"].add(name)
            b["locals"].add(name)
        info["bound"] |= captures
        b["locals"] |= captures
        for k in range(i, hend + 1):
            header_line[k] = True
        target = def_owner if b["kind"] == "def" else struct_owner
        for k in range(i, end):
            target[k] = b["id"]
        if b["kind"] == "def" and b["parent"] is not None:
            blocks[b["parent"]]["locals"].add(b["name"])
        if b["kind"] == "def" and ind == 0:
            info["top_defs"].setdefault(b["name"], []).append(raises)
    info["has_main"] = "main" in info["top_defs"]

    # BINDINGS: the file's bound names and each function's own locals
    for pat in _BINDS:
        for m in pat.finditer(use_code):
            names = _IDENT.findall(m.group(1))
            info["bound"].update(names)
            owner = def_owner[line_of(m.start())]
            if owner is not None:
                blocks[owner]["locals"].update(names)
    for b in blocks:  # a closure sees its enclosing functions' locals (parents come first)
        if b["parent"] is not None:
            b["locals"] |= blocks[b["parent"]]["locals"]

    # USES: the first line of every identifier the file reads
    first = {}
    for m in _USE.finditer(use_code):
        name = m.group(1)
        if name in first or name in KEYWORDS or name.startswith("__"):
            continue
        first[name] = m.start()
    info["uses"] = {name: line_of(pos) + 1 for name, pos in first.items()}

    # TRY SUITES: a line is inside a try of its own function when try_owner[line] == def_owner[line]
    try_owner = [None] * n
    for i in range(n):
        if stmt[i] and _TRY.match(use_lines[i]):
            k = i + 1
            while k < n and not (stmt[k] and indent[k] <= indent[i]):
                try_owner[k] = def_owner[i]
                k += 1

    # CALLS: bare calls per function (header lines are the enclosing scope's: defaults, not body calls)
    for m in _CALL.finditer(use_code):
        name = m.group(1)
        if name in KEYWORDS:
            continue
        ln = line_of(m.start())
        owner = def_owner[ln]
        if owner is None or header_line[ln]:
            continue
        b = blocks[owner]
        b["calls_all"].add(name)
        if try_owner[ln] != owner:
            b["calls_free"].append((name, ln + 1))
    # the stdlib forms that raise (RAISING_STD), unless the file defines or imports its own name
    for pat, label, base in RAISING_STD:
        own = base in info["top"] or (base in info["imp_map"] and not _external(info["imp_map"][base][0]))
        if own:
            continue
        for m in pat.finditer(use_code):
            ln = line_of(m.start())
            owner = def_owner[ln]
            if owner is not None and not header_line[ln] and try_owner[ln] != owner:
                blocks[owner]["calls_free"].append(("std:" + label, ln + 1))

    # THE CALL GRAPH (address-cycle): a top-level function's bare callees, its closures' included (they are
    # instantiated with it); a method is no node (calls through `self.` / `Type.` are not followed)
    for b in blocks:
        if b["kind"] != "def":
            continue
        t = b
        while t["parent"] is not None:
            t = blocks[t["parent"]]
        b["top_name"] = t["name"] if t["indent"] == 0 and t["kind"] == "def" else None
        if b["top_name"] is not None:
            info["graph"].setdefault(b["top_name"], set()).update(c for c in b["calls_all"] if c not in b["locals"])
    # FUNCTION VALUES TAKEN (the forms at _TAKE_ASSIGN); a name that is a local or not a top-level def of the
    # repository is dropped later (_targets), so a value of any other kind is never a take
    takes = set()

    def take(ln, name):
        owner = def_owner[ln]
        if owner is None or header_line[ln]:
            return
        b = blocks[owner]
        if b.get("top_name") and name not in b["locals"] and name not in KEYWORDS:
            takes.add((b["top_name"], name, ln + 1))
    for ln in range(n):
        if stmt[ln]:
            m = _TAKE_ASSIGN.match(use_lines[ln]) or _TAKE_RETURN.match(use_lines[ln])
            if m:
                for name in _value_refs(m.group(1)):
                    take(ln, name)
    for m in _TAKE_ARG.finditer(use_code):
        take(line_of(m.start(1)), m.group(1))
    info["takes"] = sorted(takes)

    info["funcs"] = [{"name": b["name"], "line": b["line"] + 1, "raises": b["raises"], "top": b["indent"] == 0,
                      "kind": b["kind"], "locals": b["locals"], "calls_free": b["calls_free"]}
                     for b in blocks if b["kind"] == "def"]
    _local_rules(info, blocks, use_code, use_lines, lines, stmt, indent, depth, def_owner, struct_owner, header_line,
                 line_of)
    return info


def _enclosing(blocks, def_owner, ln):
    owner = def_owner[ln]
    return blocks[owner]["name"] if owner is not None else "<module>"


#: AGENTS.md part 6 (lane w45-name-lint): the words the parser claims (RESERVED). `out` and `read` fail only in the
#: convention slot of a parameter (`def f(out: Int)`, `read x: Int`): `mut out: T` compiles (44 files on 2026-12-13)
#: and so does `mut read: T` (core/function_call.mojo). `fn`, `match` and `case` fail wherever a name stands; `read`
#: also as a local (AGENTS.md: "Never name a parameter or a local `read`").
_ANY_RESERVED = ("fn", "match", "case")
_LOCAL_RESERVED = "|".join(("read",) + _ANY_RESERVED)
_RES_DECL = re.compile(r"\b(?:var|comptime|alias|let)\s+(" + _LOCAL_RESERVED + r")(?!\w)")
_RES_AS = re.compile(r"\bas\s+(" + _LOCAL_RESERVED + r")(?!\w)")
_RES_ASSIGN = re.compile(r"^[ \t]*(" + _LOCAL_RESERVED + r")\s*(?:=(?!=)|:(?!=))", re.M)
_RES_FOR = _BINDS[2]  # the loop targets, as the bindings read them
_FN_WORD = re.compile(r"(?<![\w.])fn(?!\w)")
_PY_DEFAULT = re.compile(r"(?<![\w.])Python(?:Object)?\b[\w.\[\]]*\s*\(")
_KWARG = re.compile(r"\s*[A-Za-z_]\w*\s*=(?!=)")


def _call_args(code, open_paren):
    """The top-level argument texts of the call whose `(` is at `open_paren`."""
    return _split_top(code[open_paren + 1:_match_close(code, open_paren)])


def _local_rules(info, blocks, use_code, use_lines, lines, stmt, indent, depth, def_owner, struct_owner, header_line,
                 line_of):
    """The findings one file decides by itself: the rules of AGENTS.md part 6 a reading can check."""
    seen = set()
    n = len(use_lines)

    def add(ln, rule, name, message):  # ln 0-based
        if (ln, rule, name) not in seen:
            seen.add((ln, rule, name))
            info["local"].append((ln + 1, rule, name, message))

    def where(ln):
        return _enclosing(blocks, def_owner, ln)

    # reserved-name: a parameter or a local named a word the parser claims
    for b in blocks:
        for conv, name, _d in b["cparams"] + b["rparams"]:
            if conv == "read":
                add(b["line"], "reserved-name", "read", "the `read` convention was removed (use `imm`)")
            if (conv is None and name in ("out", "read")) or name in _ANY_RESERVED:
                add(b["line"], "reserved-name", name,
                    f"parameter named `{name}`: a reserved word, \"expected argument name\" (AGENTS.md part 6)")
    for pat in (_RES_DECL, _RES_AS, _RES_ASSIGN):
        for m in pat.finditer(use_code):
            ln = line_of(m.start(1))
            if not header_line[ln]:  # a parameter (`var read: T`) is judged by its convention slot above
                add(ln, "reserved-name", m.group(1), f"local named `{m.group(1)}`: a reserved word")
    for m in _RES_FOR.finditer(use_code):
        for name in _IDENT.findall(m.group(1)):
            if name in ("read",) + _ANY_RESERVED:
                add(line_of(m.start()), "reserved-name", name, f"loop variable named `{name}`: a reserved word")
    for m in _FN_WORD.finditer(use_code):
        add(line_of(m.start()), "reserved-name", "fn",
            "`fn` is a removed keyword: \"'fn' has been removed\" stops the parse of the whole file")

    for b in blocks:
        if b["kind"] != "def":
            continue
        # default-call: a default value that constructs a Python object (evaluated at compile time; the raising
        # repository callees are judged across files in _check_default_calls)
        for _conv, name, dflt in b["rparams"]:
            if not dflt:
                continue
            if _PY_DEFAULT.search(dflt):
                add(b["line"], "default-call", f"{b['name']}/{name}",
                    "a Python object as a default value (defaults are evaluated at compile time): pass it at the call")
            for m in _CALL.finditer(dflt):
                info["default_calls"].append((b["line"] + 1, b["name"], name, m.group(1)))
        # var-redeclare: `var x` in the function's own top block where x is one of its runtime parameters
        params = {name for _c, name, _d in b["rparams"]}
        body_indent = None
        for ln in range(b["hend"] + 1, b["end"]):
            if not stmt[ln] or def_owner[ln] != b["id"]:
                continue
            if body_indent is None:
                body_indent = indent[ln]
            if indent[ln] != body_indent:
                continue
            m = re.match(r"[ \t]*var\s+([A-Za-z_]\w*)", use_lines[ln])
            if m and m.group(1) in params:
                add(ln, "var-redeclare", f"{b['name']}/{m.group(1)}",
                    f"`var {m.group(1)}` redeclares the argument of {b['name']} (the compiler refuses the redefinition)")

    # list-positional: List[T](a, b) or List[T](n) (a literal): use a typed literal, length=/fill=, or appends
    if "List" not in info["top"]:
        for m in re.finditer(r"(?<![\w.])List\s*", use_code):
            p = m.end()
            if p < len(use_code) and use_code[p] == "[":
                p = _match_close(use_code, p) + 1
                while p < len(use_code) and use_code[p] in " \t":
                    p += 1
            if p >= len(use_code) or use_code[p] != "(":
                continue
            positional = [a.strip() for a in _call_args(use_code, p)
                          if not _KWARG.match(a) and not a.strip().startswith("*")]
            if len(positional) >= 2 or (len(positional) == 1 and re.fullmatch(r"-?\d+", positional[0])):
                ln = line_of(m.start())
                add(ln, "list-positional", where(ln),
                    "positional List[T](...) is not supported: a typed literal, length=/fill=, or appends")
    for m in re.finditer(r"__list_literal__\s*=(?!=)", use_code):
        ln = line_of(m.start())
        add(ln, "list-literal-keyword", where(ln), "never pass the compiler-internal `__list_literal__` keyword")

    # discover-kernel: `TestSuite.discover_tests[__functions_in_module()]` builds EVERY function of the module for the
    # host; one that reads a thread's position (`thread_idx`, `block_idx`, `global_idx`) is a kernel and does not compile
    # there (2026-12-16: fast_kernels2_device compiled on no GPU column). The file names its tests instead
    found_at = next((ln for ln in range(n) if re.search(r"discover_tests\s*\[\s*__functions_in_module", use_lines[ln])), None)
    if found_at is not None:
        for ln in range(n):
            m = re.search(r"\b(thread_idx|block_idx|global_idx)\s*\.", use_lines[ln])
            if m and indent[ln] > 0:
                add(found_at, "discover-kernel", where(ln), "test discovery builds this module's kernel for the host: "
                    "name the tests (`suite.test[...]()`)")
                break

    # module-assert: `comptime assert` at module scope (it belongs inside a function body)
    for ln in range(n):
        if stmt[ln] and indent[ln] == 0 and re.match(r"comptime\s+assert\b", use_lines[ln]):
            add(ln, "module-assert", "<module>", "`comptime assert` at module scope: put it inside a function body")

    # memcpy-keywords: unsafe_memcpy takes dest=, src=, count= only
    if "unsafe_memcpy" not in info["top"]:
        for m in re.finditer(r"(?<![\w.])unsafe_memcpy\s*(?:\[[^\]\n]*\])?\s*\(", use_code):
            args = _call_args(use_code, m.end() - 1)
            if any(not re.match(r"\s*(?:dest|src|count)\s*=(?!=)", a) for a in args):
                ln = line_of(m.start())
                add(ln, "memcpy-keywords", where(ln), "unsafe_memcpy requires the dest=, src= and count= keywords")

    # sort-parameter: std sort takes its comparator as a runtime argument, sort(span, comparator)
    imported_sort = info["imp_map"].get("sort")
    if imported_sort and _external(imported_sort[0]):
        for m in re.finditer(r"(?<![\w.])sort\s*\[", use_code):
            ln = line_of(m.start())
            add(ln, "sort-parameter", where(ln), "std sort takes its comparator as a runtime argument: sort(span, cmp)")

    # parameter-decorator: `comptime if` / `comptime for` no longer accept @parameter
    for ln in range(n):
        if stmt[ln] and use_lines[ln].strip() == "@parameter":
            k = ln + 1
            while k < n and not stmt[k]:
                k += 1
            if k < n and re.match(r"[ \t]*comptime\s+(?:if|for)\b", use_lines[k]):
                add(ln, "parameter-decorator", where(ln), "`comptime if` / `comptime for` take no @parameter decorator")

    # field-anyorigin, struct-param-unqualified: a struct field's type
    for b in blocks:
        if b["kind"] != "struct":
            continue
        sparams = [name for _c, name, _d in b["cparams"]]
        field_indent = None
        for ln in range(b["hend"] + 1, b["end"]):
            if not stmt[ln] or struct_owner[ln] != b["id"] or def_owner[ln] != b["parent"]:
                continue
            if field_indent is None:
                field_indent = indent[ln]
            if indent[ln] != field_indent:
                continue
            j = ln + 1
            while j < n and depth[j] > 0:
                j += 1
            m = re.match(r"\s*var\s+([A-Za-z_]\w*)\s*:\s*(.*)$", " ".join(use_lines[ln:j]), re.S)
            if not m:
                continue
            field = f"{b['name']}.{m.group(1)}"
            typ = re.split(r"(?<![=<>!])=(?!=)", m.group(2), maxsplit=1)[0]
            if re.search(r"\b\w*AnyOrigin\b", typ):
                add(ln, "field-anyorigin", field,
                    "struct fields cannot expose AnyOrigin: hold the buffer, or the address as an Int")
            for p in sparams:
                if re.search(r"(?<![\w.])" + re.escape(p) + r"(?!\w)", typ):
                    add(ln, "struct-param-unqualified", field,
                        f"the struct parameter {p} in a field's type must be written Self.{p}")


def _external(mod):
    return mod.split(".")[0] in EXTERNAL_ROOTS


class Index:
    """The joined summaries: modules, packages, the names each module answers, and the repository's top-level names."""

    def __init__(self, infos, overlay=None):
        self.by_mod = {}
        self.packages = set()
        for info in infos:
            mod = module_of(info["path"])
            if mod is None:
                continue
            self.by_mod[mod] = info
            parts = mod.split(".")
            for k in range(1, len(parts) + (1 if info["path"].endswith("/__init__.mojo") else 0)):
                self.packages.add(".".join(parts[:k]))
        self.top_dirs = {p.split(".")[0] for p in self.packages}
        #: overlay: target module -> source module (the split build copies the source over the target)
        self.overlay = {}
        for target, source in (overlay or {}).items():
            t, s = module_of("src/" + target), module_of("src/" + source)
            if t and s:
                self.overlay[t] = s
        self.defined = {}  # top-level name -> [modules defining it]
        for mod, info in self.by_mod.items():
            for name in info["top"]:
                self.defined.setdefault(name, []).append(mod)

    def status(self, mod):
        """external | generated | module | package | missing."""
        if _external(mod):
            return "external"
        if mod.startswith(GENERATED_PREFIXES):
            return "generated"
        if mod in self.by_mod:
            return "module"
        if mod in self.packages:
            return "package"
        if mod.split(".")[0] in self.top_dirs:
            return "missing"
        return "external"

    def answers(self, mod, name):
        """Whether `from mod import name` resolves (mod a repository module): a top-level name, a name the module
        imports (one level of re-export), a submodule, or either file of an overlay pair."""
        if f"{mod}.{name}" in self.by_mod or f"{mod}.{name}" in self.packages:
            return True
        for m in (mod, self.overlay.get(mod)):
            info = self.by_mod.get(m) if m else None
            if info is None:
                continue
            if info["star"] or name in info["top"] or name in info["imp_map"]:
                return True
            if any(alias == name for _l, _m, alias in info["mod_imports"]):
                return True
        return False


def _finding(info, line, rule, name, message):
    return (info["path"], line, rule, name, message)


def check(infos, overlay=None):
    """[(repository path, line, rule, name, message)] over parsed summaries."""
    index = Index(infos, overlay)
    found = []
    for info in infos:
        for line, rule, name, message in info["local"]:
            found.append(_finding(info, line, rule, name, message))
        _check_imports(index, info, found)
        _check_unknown(index, info, found)
        _check_raises(index, info, found)
    _check_cycles(index, infos, found)
    return sorted(set(found), key=lambda f: (f[0], f[1], f[2], f[3]))


def _check_cycles(index, infos, found):
    """address-cycle: a function f whose value is taken inside a top-level function g that f reaches through at
    least one bare call (the compiler refuses the instantiation that recursively requires itself; job 0102,
    meta_iterimp_renew_address taking meta_iterimp_renew_v1's address inside the admission's own cycle).

    EXACT, NO BOUND (lane w50-tools; the old breadth-first search per take stopped at 40 levels and 50,000 nodes and
    passed what it cut, and the whole src/ graph is larger than that bound). The resolved call graph is built once,
    its strongly connected components found once (iterative Tarjan), and each component carries the takers it reaches
    as one bit per taker, OR-ed up the condensation (Tarjan numbers a component after every component it reaches), so
    each take is one bit test; only a finding's chain is searched (breadth first, shortest)."""
    adj = {}
    for info in infos:
        for name, callees in info["graph"].items():
            out = adj.setdefault((info["path"], name), set())
            for callee in callees:
                out.update((mi["path"], nm) for mi, nm in _targets(index, info, callee))
    takes = []
    for info in infos:
        for taker, name, line in info["takes"]:
            targets = _targets(index, info, name)
            if len(targets) == 1:
                start, goal = (targets[0][0]["path"], targets[0][1]), (info["path"], taker)
                adj.setdefault(start, set())
                adj.setdefault(goal, set())
                takes.append((info, line, name, taker, start, goal))
    if not takes:
        return
    comp, ncomp = _components(adj)
    bit = {}
    for t in takes:
        bit.setdefault(t[5], len(bit))
    own, loop, succ = [0] * ncomp, [False] * ncomp, [set() for _ in range(ncomp)]
    for goal, b in bit.items():
        own[comp[goal]] |= 1 << b
    for node, outs in adj.items():
        c = comp[node]
        for other in outs:
            d = comp[other]
            if d == c:
                loop[c] = True  # a component with an inner edge: every member reaches every member, itself too
            else:
                succ[c].add(d)
    reach = [0] * ncomp
    for c in range(ncomp):  # successors first (Tarjan's numbering)
        r = own[c] if loop[c] else 0
        for d in succ[c]:
            r |= own[d] | reach[d]
        reach[c] = r
    for info, line, name, taker, start, goal in takes:
        if not (reach[comp[start]] >> bit[goal]) & 1:
            continue
        chain = _chain(adj, start, goal)
        found.append(_finding(info, line, "address-cycle", name,
                              f"{name}'s address is taken in {taker}, which {name} reaches: {' -> '.join(chain)} "
                              f"(the instantiation would require itself): publish it by key or flag instead"))


def _components(adj):
    """({node: component id}, count): the strongly connected components of `adj` (iterative Tarjan: no recursion
    limit), numbered so that a component's id is above the id of every other component it reaches."""
    index, low, comp, stack, on = {}, {}, {}, [], set()
    count = ncomp = 0
    for root in adj:
        if root in index:
            continue
        index[root] = low[root] = count
        count += 1
        stack.append(root)
        on.add(root)
        work = [(root, iter(adj.get(root, ())))]
        while work:
            node, it = work[-1]
            descended = False
            for other in it:
                if other not in index:
                    index[other] = low[other] = count
                    count += 1
                    stack.append(other)
                    on.add(other)
                    work.append((other, iter(adj.get(other, ()))))
                    descended = True
                    break
                if other in on:
                    low[node] = min(low[node], index[other])
            if descended:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp[w] = ncomp
                    if w == node:
                        break
                ncomp += 1
    return comp, ncomp


def _chain(adj, start, goal):
    """The names on a shortest call path start -> ... -> goal (at least one call), breadth first."""
    parent, frontier = {start: None}, [start]
    while frontier:
        nxt = []
        for node in frontier:
            for other in sorted(adj.get(node, ())):
                if other == goal:
                    chain = [goal[1]]
                    while node is not None:
                        chain.append(node[1])
                        node = parent[node]
                    return list(reversed(chain))
                if other not in parent:
                    parent[other] = node
                    nxt.append(other)
        frontier = nxt
    return [start[1], "...", goal[1]]


def _targets(index, info, name, hops=1):
    """[(module summary, name)] of the top-level functions a bare call `name(` in `info` reaches: the file's own, or
    the imported module's (an overlay pair: both files'), following a re-export `hops` levels. [] when the name is
    the file's struct or constant, or resolves to nothing the reading can see."""
    if name in info["top"]:
        return [(info, name)] if name in info["top_defs"] else []
    imp = info["imp_map"].get(name)
    if not imp:
        return []
    mod, orig = imp
    out = []
    for m in (mod, index.overlay.get(mod)):
        mi = index.by_mod.get(m) if m else None
        if mi is None:
            continue
        if orig in mi["top_defs"]:
            out.append((mi, orig))
        elif orig not in mi["top"] and hops > 0 and orig in mi["imp_map"]:
            out += _targets(index, mi, orig, hops - 1)
    return out


def _all_raise(targets):
    """Whether every definition of every target is declared raises (an overload that does not raise: not sure)."""
    return bool(targets) and all(all(mi["top_defs"][nm]) for mi, nm in targets)


def _check_raises(index, info, found):
    """raises: a function without `raises` calling, outside a try suite of its own, a function whose every definition
    raises (same file, or imported one hop), or a raising stdlib form; default-call: a parameter default that calls a
    raising function."""
    for f in info["funcs"]:
        if f["raises"]:
            continue
        reported = set()
        for callee, line in f["calls_free"]:
            if callee in reported:
                continue
            if callee.startswith("std:"):
                label = callee[4:]
            elif callee in f["locals"] or not _all_raise(_targets(index, info, callee)):
                continue
            else:
                label = callee
            reported.add(callee)
            found.append(_finding(info, line, "raises", f"{f['name']}/{label}",
                                  f"{f['name']} does not raise but calls {label} (declared raises) outside a try: "
                                  f"declare {f['name']} raises or catch it"))
    for line, fname, pname, callee in info["default_calls"]:
        if _all_raise(_targets(index, info, callee)):
            found.append(_finding(info, line, "default-call", f"{fname}/{pname}",
                                  f"the default of {pname} calls {callee}, which raises (defaults are evaluated at "
                                  f"compile time): pass the value at the call site"))


def _check_imports(index, info, found):
    """import-missing: an imported name its repository module does not answer, or a missing repository module."""
    for line, mod, name, _alias in info["imports"]:
        status = index.status(mod)
        if status == "missing":
            found.append(_finding(info, line, "import-missing", mod,
                                  f"module {mod} is in no file of an import root (src/, tests/)"))
        elif status == "module" and not index.answers(mod, name):
            found.append(_finding(info, line, "import-missing", f"{mod}.{name}",
                                  f"{mod} neither defines nor imports {name}"))
        _check_main_imported(index, info, line, mod, found)
    for line, mod, _alias in info["mod_imports"]:
        if index.status(mod) == "missing":
            found.append(_finding(info, line, "import-missing", mod,
                                  f"module {mod} is in no file of an import root (src/, tests/)"))
        _check_main_imported(index, info, line, mod, found)


def _check_main_imported(index, info, line, mod, found):
    """main-imported (AGENTS.md part 6): a module containing main() cannot be imported as a package; its reusable
    bodies belong in a suite module with run_checks()."""
    target = index.by_mod.get(mod)
    if target is not None and target["has_main"] and target["path"] != info["path"]:
        found.append(_finding(info, line, "main-imported", mod,
                              f"{mod} defines main(): move the imported bodies into a suite module"))


def _check_unknown(index, info, found):
    """unknown-name: a name the file reads, neither binds nor imports, that a repository module defines."""
    if info["star"]:
        return
    bound = info["bound"]
    for name, line in info["uses"].items():
        if len(name) < 3 or name in BUILTINS or name in bound or name in info["top"]:
            continue
        mods = index.defined.get(name)
        if not mods:
            continue
        where = ", ".join(sorted(mods)[:3]) + (" ..." if len(mods) > 3 else "")
        found.append(_finding(info, line, "unknown-name", name, f"not bound or imported here; defined in {where}"))


# ---------------------------------------------------------------- loading, the allow list, the command

_ALLOW_LINE = re.compile(r"^([^:#\s]+):([a-z][a-z-]*):(\S+)\s+#\s*\S")


def _join_continued(text):
    """Lines ending in a backslash joined into one logical line (a multi-line import), the lines they
    took left empty so every later line keeps its number."""
    out, held, taken = [], "", 0
    for line in text.split("\n"):
        if line.rstrip().endswith("\\"):
            held += line.rstrip()[:-1] + " "
            taken += 1
            continue
        out.append(held + line)
        out.extend([""] * taken)
        held, taken = "", 0
    if held:
        out.append(held)
    return "\n".join(out)



def read_allow(text):
    """({(path, rule, name): line}, [malformed lines])."""
    allow, bad = {}, []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _ALLOW_LINE.match(line)
        if not m:
            bad.append(raw)
            continue
        allow[(m.group(1), m.group(2), m.group(3))] = raw
    return allow, bad


def judge(found, allow, paths=None):
    """(unlisted findings, stale allow keys); with `paths` (report paths) stale keys of those files only."""
    keys = {(import_rel(p), r, nm) for p, _l, r, nm, _m in found}
    unlisted = [f for f in found if (import_rel(f[0]), f[2], f[3]) not in allow]
    stale = sorted(k for k in set(allow) - keys if paths is None or k[0] in paths)
    return unlisted, stale


def _in_scope(path):
    return path.startswith(SCOPE) and path.endswith(".mojo")


def tracked(root):
    """The repository paths of the .mojo files in scope: git's tracked files, else (a fixture tree) a walk."""
    try:
        out = subprocess.run(["git", "ls-files", "--", "src", "tests/native"], cwd=root, check=True,
                             capture_output=True, text=True).stdout.split("\n")
        names = [p for p in out if _in_scope(p)]
        if names:
            return names
    except (OSError, subprocess.CalledProcessError):
        pass
    root = Path(root)
    return sorted(str(p.relative_to(root)) for top in SCOPE for p in (root / top).rglob("*.mojo")
                  if _in_scope(str(p.relative_to(root))))


def _parse_job(job):
    root, path = job
    return parse(path, _join_continued((Path(root) / path).read_text(errors="replace")))


def parse_all(root, paths, workers=None):
    """Every file parsed, across `workers` processes (default: the host's cores)."""
    jobs = [(str(root), p) for p in paths]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers or os.cpu_count() or 1) as ex:
        return list(ex.map(_parse_job, jobs, chunksize=8))


def read_overlay(root):
    path = Path(root) / UNITS_JSON
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("front", {}).get("overlay", {})


def changed_since(root, sha):
    """The repository paths changed since `sha` (committed, staged, unstaged and untracked)."""
    diff = subprocess.run(["git", "diff", "--name-only", sha, "--"], cwd=root, check=True, capture_output=True,
                          text=True).stdout.split("\n")
    new = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=root, check=True,
                         capture_output=True, text=True).stdout.split("\n")
    return {p for p in diff + new if p}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--changed-since", default="", metavar="SHA",
                    help="report findings in files changed since SHA only (every file is still read: the index)")
    ap.add_argument("--rule", action="append", default=[], help="report only these rules (repeatable)")
    ap.add_argument("--workers", type=int, default=0, help="worker processes (default: the host's cores)")
    a = ap.parse_args()
    paths = tracked(a.root)
    infos = parse_all(a.root, paths, a.workers or None)
    found = check(infos, read_overlay(a.root))
    report_paths = None
    if a.changed_since:
        changed = changed_since(a.root, a.changed_since)
        found = [f for f in found if f[0] in changed]
        report_paths = {import_rel(p) for p in changed}
    if a.rule:
        found = [f for f in found if f[2] in a.rule]
    allow_path = Path(a.root) / ALLOW
    allow, bad = read_allow(allow_path.read_text() if allow_path.exists() else "")
    if a.rule:
        allow = {k: v for k, v in allow.items() if k[1] in a.rule}
    unlisted, stale = judge(found, allow, report_paths)
    for raw in bad:
        print(f"NAMELINT FAIL malformed allow line: {raw}")
    for path, line, rule, name, message in unlisted:
        print(f"NAMELINT FAIL {import_rel(path)}:{line} {rule} {name}: {message}")
    for p, r, nm in stale:
        print(f"NAMELINT FAIL stale allow line (matches nothing): {p}:{r}:{nm}")
    ok = not (unlisted or stale or bad)
    print(f"NAMELINT {'PASS' if ok else 'FAIL'} {len(paths)} files, {len(found)} findings, "
          f"{len(found) - len(unlisted)} allowed, {len(unlisted)} unlisted, {len(stale)} stale, {len(bad)} malformed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
