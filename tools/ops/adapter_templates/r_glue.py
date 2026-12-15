# SPDX-License-Identifier: Apache-2.0
"""THE R ADAPTER'S C GLUE, GENERATED (lane w140, 2026-12-14; tools/ops/gen_adapters.py --lang r, from r_template.render).

Writes, beside the R files r_template.py writes:

    r/mojolearn/src/mojolearn_glue.c   the .Call entries: adapter_templates/r_glue.c.in, the fixed text (the SEXP
                                       conversions, the error raising, the finalizers, the protect counts), with the
                                       parts capi/mojolearn_api.json gives filled in at its four marks:
                                       @ML_GENERATED@   the "GENERATED ...; do not edit" lines
                                       @ML_ABI_CHECK@   the C API version the file is made for ("abi_version"): any
                                                        other mojolearn_core.h stops the compile (#error)
                                       @ML_WORDS@       the core's device and numeric mode words ("device_codes",
                                                        "mode_codes"; their "default" request words left out), read by
                                                        ml_column and ml_used
    r/mojolearn/src/init.c             the registration: one prototype and one R_CallMethodDef row per entry of the glue
                                       (every line `SEXP ml_<name>(SEXP a, ...) {`), in the glue's order, its argument
                                       count from its signature
    r/mojolearn/src/mojolearn_core_api.h  THE CORE HEADER'S CONSTANTS AND TYPES, without its function declarations:
                                       the text and abi items of tools/ops/gen_core_header.py's `model` (from
                                       src/capi/mojolearn_core.h.in) rendered as it renders them (its function items
                                       left out), its
                                       `#include "mojolearn_estimators.h"` line replaced by MOJOLEARN_SCHEMA_HASH from
                                       the manifest ("schema_hash"), the one name the glue reads from that header

THE LIBRARY IS OPENED AT RUN TIME (CRAN preparation, 2026-12-15): the package compiles with no Mojolearn header and
links no Mojolearn library, so it installs and loads on a machine without them (CRAN's machines, Windows). The fourth
mark of the template, @ML_CORE_TABLE@, is filled with the TABLE of the core functions the glue calls (each function
item of tools/ops/gen_core_header.py's `model`, from the C blocks of src/capi/mojolearn_core_capi.mojo, whose name is
called in the template's code, its comments left out): one
pointer type per function from its C declarations, an ABSENT stand-in per function (it returns 2, "refused before the
core"; mojolearn_core_last_error's copies the sentence R set, so every entry refuses in that one sentence while no
library is loaded), the table initialized with the stand-ins, the names in table order (ml_core_names, which R reads
through ml_core_symbols), the setter ml_bind uses, and one macro per function, `#define mojolearn_x
(*ml_core.mojolearn_x)`, so the template's calls stay written as calls. R/library.R opens the library with dyn.load and
hands every address to ml_bind ONCE, at load; each call then goes through its pointer, as a call into a linked
library goes through its PLT slot: no lookup per call.

THE CALL CHECK (`call_problems`): every `.Call(C_ml_<name>, ...)` (or `mojolearn:::C_ml_<name>`) of
r/mojolearn/R/*.R (R/estimators_generated.R as rendered in the same run) and r/mojolearn/tests/*.R (the forms test;
tests/testthat went 2026-12-14) names an
entry with the same argument count, and every entry is called from one of them (a test's probe counts). R's comments and strings are blanked before the calls are
read, so a call quoted in a comment is not one. A problem stops the render (ValueError naming the file, the line, the
entry and both counts): a .Call R makes with a count the registration does not have fails only when it runs.

The glue's entries are GENERIC (no entry names an estimator, a parameter or a method): the manifest describes the
estimators and functions those entries reach by name at run time, not the entries, so the entries' bodies are template
text and what the manifest fixes is filled in. Two files from one template and the R files: one unit, serial by nature
(milliseconds).
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # (tools/ops/adapter_templates -> the checkout)
TEMPLATE = HERE / "r_glue.c.in"
GLUE = "r/mojolearn/src/mojolearn_glue.c"
INIT = "r/mojolearn/src/init.c"
API_HEADER = "r/mojolearn/src/mojolearn_core_api.h"
#: the core header's inputs (tools/ops/gen_core_header.py `model` reads them): its text and constants, and the C blocks
#: of its function declarations beside the exports
CORE_HEADER_DATA = "src/capi/mojolearn_core.h.in and the C blocks of src/capi/mojolearn_core_capi.mojo"
#: the core header's last text line that this package's header replaces with MOJOLEARN_SCHEMA_HASH
ESTIMATORS_INCLUDE = '#include "mojolearn_estimators.h"'
#: what every absent stand-in returns: the header's "2: this library refused the arguments before the core"
ABSENT_RC = 2
#: the bytes the "library not loaded" sentence may take (R/library.R's sentences are far shorter; a longer one is cut)
ABSENT_CAP = 1024

API_HEAD = """/* SPDX-License-Identifier: Apache-2.0
 * GENERATED by tools/ops/gen_adapters.py --lang r from src/capi/mojolearn_core.h.in (tools/ops/
 * adapter_templates/r_glue.py); do not edit.
 *
 * The constants and types of mojolearn_core.h, without its function declarations: the glue calls the core's functions
 * through the table it makes at load (src/mojolearn_glue.c, ml_bind), so the package compiles without the core's
 * header and links no Mojolearn library. MOJOLEARN_SCHEMA_HASH is the manifest's (mojolearn_estimators.h carries the
 * same number). */"""
GENERATED_R = "r/mojolearn/R/estimators_generated.R"
R_DIRS = ("r/mojolearn/R", "r/mojolearn/tests")

GENERATED = (" * GENERATED by tools/ops/gen_adapters.py --lang r from capi/mojolearn_api.json and\n"
             " * tools/ops/adapter_templates/r_glue.c.in; do not edit.")

INIT_HEAD = """/* SPDX-License-Identifier: Apache-2.0
 * GENERATED by tools/ops/gen_adapters.py --lang r from tools/ops/adapter_templates/r_glue.c.in (its SEXP ml_* entries);
 * do not edit.
 *
 * The package's native routines, registered so R finds them by symbol (NAMESPACE: useDynLib with
 * .registration = TRUE, .fixes = "C_": R calls them as C_ml_*). No dynamic lookup. The entry points are GENERIC
 * (src/mojolearn_glue.c): no routine names an estimator. */
#include <stdlib.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
"""

INIT_TAIL = """
void R_init_mojolearn(DllInfo *dll) {
    R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
"""

#: an entry of the glue: `SEXP ml_<name>(<arguments>) {` at the start of a line, its arguments on one or more lines
ENTRY = re.compile(r"^SEXP (ml_\w+)\(([^)]*)\) \{$", re.M)
#: a .Call of an entry in R code (comments and strings blanked first)
CALL = re.compile(r"\.Call\(\s*(?:mojolearn:::)?C_(ml_\w+)")
WORD = re.compile(r"[a-z][a-z_]*")


def abi_check(manifest):
    """The compile-time check of the header's C API version against the manifest's."""
    abi = int(manifest["abi_version"])
    return ("/* the C API version capi/mojolearn_api.json was made for (lane w140): a mojolearn_core.h of any other\n"
            " * version stops the compile here, before a call is compiled against it */\n"
            "#if MOJOLEARN_CORE_ABI_VERSION != %d\n"
            "#error \"mojolearn_glue.c was generated for C API version %d: run python3 tools/ops/gen_adapters.py --lang r\"\n"
            "#endif" % (abi, abi))


def word_function(name, codes, what, default="unknown", word=WORD):
    """`static const char *<name>(int64_t code)`: the word of each code of `codes` (a manifest word -> code table, its
    "default" request word left out), `default` for any other code. Each word must match `word` (one plain word: R's
    glue and the MATLAB and Lean C files' generated words header, plan.c_words_header, render with this one function)."""
    pairs = sorted(((code, w) for w, code in codes.items() if w != "default"), key=lambda p: p[0])
    seen = set()
    lines = ["static const char *%s(int64_t code) {" % name, "    switch (code) {"]
    for code, w in pairs:
        if not word.fullmatch(w) or code in seen:
            raise ValueError("r_glue: capi/mojolearn_api.json %s: word %r of code %r is not one plain word of its own "
                             "code" % (what, w, code))
        seen.add(code)
        lines.append('        case %d: return "%s";' % (int(code), w))
    lines += ['        default: return "%s";' % default, "    }", "}"]
    return lines


#: a helper of a hand-written C file that calls the core through its table: `static ... ml_<name>(` at a line's start
#: (or LEAN_EXPORT), so a helper whose name is also a core function's (`ml_member_call`) is not taken for one
_DEFINED = re.compile(r"^(?:static|LEAN_EXPORT)\b[^;=(]*\bml_(\w+)\s*\(", re.M)
#: a macro definition with its continuation lines: its name and its body
_DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+(\w+)((?:[^\n]*\\\n)*[^\n]*)", re.M)


def adapter_entries(data, source, prefix="ml_"):
    """The core functions a hand-written C file calls through its table of pointers (`<prefix><name>` for
    `mojolearn_<name>`): every `<prefix><name>(` of `source` (comments and string literals blanked: c_code) whose
    `mojolearn_<name>` is a function item of the core header's data, less the helpers the file defines itself
    (_DEFINED), in the data's order, without the `mojolearn_` prefix. The MATLAB gateway and the Lean C file resolve
    exactly these at load (their words header's ML_ENTRIES, plan.c_words_header). ValueError when it finds none, and
    ValueError naming it for a use this reading cannot see whole: a macro that pastes names (`##`) other than the ones
    the file expands over ML_ENTRIES itself (its declare and resolve), or a core function's pointer taken without a
    call (`<prefix><name>` with no `(`: a table of function pointers), so such a file is refused here, by name, and
    never left to a compile error on a user's machine."""
    code = c_code(source)
    over_entries = set(re.findall(r"\bML_ENTRIES\s*\(\s*(\w+)\s*\)", code))
    for m in _DEFINE.finditer(code):
        if "##" in m.group(2) and m.group(1) not in over_entries:
            raise ValueError("r_glue: the C file's macro %s (line %d) pastes a name (##): a core function reached "
                             "through it is not seen by adapter_entries; call it as %s<name>(...)"
                             % (m.group(1), code.count("\n", 0, m.start()) + 1, prefix))
    core = {item["function"][len("mojolearn_"):] for item in data["items"]
            if "function" in item and item["function"].startswith("mojolearn_")}
    defined = set(_DEFINED.findall(code))
    called = set(re.findall(r"\b%s(\w+)\s*\(" % re.escape(prefix), code)) - defined
    named = set(re.findall(r"\b%s(\w+)\b" % re.escape(prefix), code)) - defined
    unseen = sorted((named - called) & core)
    if unseen:
        raise ValueError("r_glue: the C file names %s without calling it (a pointer taken, a table of functions): "
                         "adapter_entries lists only calls %s<name>(...)" % (", ".join(prefix + n for n in unseen),
                                                                           prefix))
    out = [item["function"][len("mojolearn_"):] for item in data["items"]
           if "function" in item and item["function"].startswith("mojolearn_")
           and item["function"][len("mojolearn_"):] in called]
    if not out:
        raise ValueError("r_glue: the C file calls no core function through %s<name>(...)" % prefix)
    return out


def words(manifest):
    """The device and mode word functions ml_column and ml_used answer with."""
    out = ["/* The core's words for its device and numeric mode codes (capi/mojolearn_api.json \"device_codes\" and",
           " * \"mode_codes\", the \"default\" request words left out): what ml_column and ml_used answer, \"unknown\" for",
           " * a code the manifest does not name */"]
    out += word_function("ml_device_name", manifest.get("device_codes", {}), "device_codes")
    out.append("")
    out += word_function("ml_mode_name", manifest.get("mode_codes", {}), "mode_codes")
    out.append("")
    # the vendor words (the manifest's vendor_codes) and the operations that change no state (its ops_keep_state),
    # read by ml_column, ml_used and ml_plain_call instead of tables of the glue's own
    out.append("/* The vendor words (\"vendor_codes\") and the operations that change no state (\"ops_keep_state\") */")
    out += word_function("ml_vendor_name", manifest["vendor_codes"], "vendor_codes")
    out.append("")
    keep = sorted(manifest["op_codes"][k] for k in manifest["ops_keep_state"])
    out += ["static int ml_op_keeps_state(int64_t op) {", "    switch (op) {"]
    out += ["        case %d:" % c for c in keep]
    out += ["            return 1;", "        default:", "            return 0;", "    }", "}"]
    return "\n".join(out)


def _gen_core_header():
    """tools/ops/gen_core_header.py, loaded by path (its `render` writes the header's items; one renderer)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_core_header", HERE.parent / "gen_core_header.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def core_header_model(repo=REPO):
    """The core header's model (tools/ops/gen_core_header.py `model`: its text items, the ABI line and the function
    items from the C blocks beside the exports) of the checkout `repo`. ValueError when its inputs have a problem (the
    header could not be made from them either)."""
    data, problems = _gen_core_header().model(Path(repo) / "src")
    if problems:
        raise ValueError("r_glue: the core header's inputs (%s) have %d problems (run python3 "
                         "tools/ops/gen_core_header.py --check):\n  %s" % (CORE_HEADER_DATA, len(problems),
                                                                           "\n  ".join(problems)))
    return data


def c_code(text):
    """`text` (C source) with every comment and the inside of every string and character literal blanked (newlines
    kept), so a function named only in a comment or a message ("mojolearn_save_state() ..." in an error text, which
    names R's function) is not a call."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            for k in range(i, end):
                if out[k] != "\n":
                    out[k] = " "
            i = end
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif c in "\"'":
            i += 1
            while i < n and text[i] != c and text[i] != "\n":
                if text[i] == "\\" and i + 1 < n:
                    out[i] = " "
                    i += 1
                out[i] = " "
                i += 1
            i += 1
        else:
            i += 1
    return "".join(out)


def api_header(data, manifest, opening=API_HEAD, functions=False):
    """r/mojolearn/src/mojolearn_core_api.h: the core header's items but its functions, rendered by
    gen_core_header.render, its estimators include replaced by MOJOLEARN_SCHEMA_HASH. OPENING is the file's own opening
    comment (it ends with its closing mark). FUNCTIONS keeps the function declarations too: the Lean 4 package's
    lean/c/mojolearn_core.h (adapter_templates/lean_template.py), whose C file resolves each entry into a pointer typed
    by the header's own prototype. One renderer of a package's copy of the core header, for both."""
    gch = _gen_core_header()
    kept = data if functions else {"abi_version": data["abi_version"],
                                   "items": [i for i in data["items"] if "function" not in i]}
    lines = gch.render(kept).split("\n")
    # the core header's own first lines (SPDX, its GENERATED lines) give way to this file's head
    head = 1 + len(gch.GENERATED_LINES)
    if lines[0] != gch.SPDX_LINE or lines[1:head] != list(gch.GENERATED_LINES):
        raise ValueError("r_glue: gen_core_header.render no longer starts with its SPDX and GENERATED lines")
    body = lines[head:]
    at = [k for k, line in enumerate(body) if line.strip() == ESTIMATORS_INCLUDE]
    if len(at) != 1:
        raise ValueError("r_glue: %s holds the line %s %d times (once: this package's header replaces it with "
                         "MOJOLEARN_SCHEMA_HASH)" % (CORE_HEADER_DATA, ESTIMATORS_INCLUDE, len(at)))
    schema_hash = int(manifest["schema_hash"])
    body[at[0]] = ("/* the schema hash (mojolearn_core_schema_hash() of a library built from the same schema; "
                   "capi/mojolearn_api.json \"schema_hash\") */\n#define MOJOLEARN_SCHEMA_HASH %dLL" % schema_hash)
    # The core header's opening comment goes on after its GENERATED lines (" *" lines up to its own closing mark):
    # this file's head then stays open and that comment closes it. Closing the head first left those lines outside
    # any comment (the first R CMD check: "a type specifier is required for all declarations").
    head_text = opening
    if body and body[0].lstrip().startswith("*"):
        if not opening.endswith(" */"):
            raise ValueError("r_glue: the header's opening comment (API_HEAD or the caller's) no longer ends with its "
                             "closing mark")
        head_text = opening[:-len(" */")]
    return head_text + "\n" + "\n".join(body)


def core_functions(data, template):
    """[(name, [(C type, C name), ...])] of the function items of the core header's data that the template's code calls
    (comments left out), in the data's order. A function whose name is also a type of the header is refused (its
    macro would rename the type)."""
    gch = _gen_core_header()
    code = c_code(template)
    called = set(re.findall(r"\b(mojolearn_\w+)\s*\(", code))
    types = set(re.findall(r"\btypedef\s+struct\s+(mojolearn_\w+)", "\n".join(
        line for item in data["items"] if "text" in item for line in item["text"])))
    out = []
    for item in data["items"]:
        if "function" not in item or item["function"] not in called:
            continue
        name = item["function"]
        if name in types:
            raise ValueError("r_glue: %s is both a function and a type of %s" % (name, CORE_HEADER_DATA))
        decls = []
        for d in [d for line in item["args"] for d in line]:
            parsed = gch.c_arg(d)
            if parsed is None:
                raise ValueError("r_glue: %s: %r is not a C declaration" % (name, d))
            decls.append(parsed)
        out.append((name, decls))
    known = {n for n, _ in out}
    missing = sorted(n for n in called if n not in known and n != "mojolearn_select_library")
    if missing:
        raise ValueError("r_glue: %s calls %s, which %s does not declare" % (TEMPLATE.name, ", ".join(missing),
                                                                           CORE_HEADER_DATA))
    if "mojolearn_core_last_error" not in known:
        raise ValueError("r_glue: %s does not call mojolearn_core_last_error (the absent library's sentence is "
                         "read through it)" % TEMPLATE.name)
    return out


def _params(decls):
    return ", ".join("%s %s" % (t, n) if not t.endswith("*") else "%s%s" % (t, n) for t, n in decls) or "void"


def core_table(functions):
    """The text of the @ML_CORE_TABLE@ mark (module note: the table, the stand-ins, the names, the setter, the macros)."""
    out = ["/* THE CORE'S FUNCTIONS, THROUGH ONE TABLE (tools/ops/adapter_templates/r_glue.py, from",
           " * src/capi/mojolearn_core_capi.mojo's C blocks: the %d functions this file calls). The package links no Mojolearn" % len(functions),
           " * library: R/library.R opens it at load (dyn.load) and hands every function's address to ml_bind ONCE; each call",
           " * below goes through its pointer (the macros at the end of this block), as a call into a linked library goes",
           " * through its PLT slot: no lookup per call. Until then every pointer is its ABSENT stand-in: it returns %d" % ABSENT_RC,
           " * (\"refused before the core\") and mojolearn_core_last_error's stand-in gives g_ml_absent, the sentence",
           " * R/library.R set (how to get the library, or why this platform has none), so every entry refuses in it. */",
           "#define ML_ABSENT_CAP %d" % ABSENT_CAP,
           "static char g_ml_absent[ML_ABSENT_CAP] = \"mojolearn: the Mojolearn library is not loaded\";",
           "static int g_ml_bound = 0; /* 1 once ml_bind has set every pointer */", ""]
    for name, decls in functions:
        out.append("typedef int64_t (*ml_fn_%s)(%s);" % (name, _params(decls)))
    out.append("")
    for name, decls in functions:
        out.append("static int64_t ml_absent_%s(%s) {" % (name, _params(decls)))
        if name == "mojolearn_core_last_error":
            if [t for t, _ in decls] != ["char *", "int64_t"]:
                raise ValueError("r_glue: mojolearn_core_last_error is no longer (char *buf, int64_t cap): its absent "
                                 "stand-in copies the sentence into that buffer")
            buf, cap = decls[0][1], decls[1][1]
            out += ["    int64_t n = (int64_t)strlen(g_ml_absent);",
                    "    if (%s != NULL && %s > 0) {" % (buf, cap),
                    "        size_t k = (size_t)(n < %s ? n : %s - 1);" % (cap, cap),
                    "        memcpy(%s, g_ml_absent, k);" % buf,
                    "        %s[k] = '\\0';" % buf,
                    "    }",
                    "    return n;"]
        else:
            out += ["    (void)%s;" % n for _, n in decls]
            out.append("    return %d;" % ABSENT_RC)
        out.append("}")
    out += ["", "static struct {"]
    out += ["    ml_fn_%s %s;" % (name, name) for name, _ in functions]
    out.append("} ml_core = {")
    out += ["    ml_absent_%s%s" % (name, "," if k < len(functions) - 1 else "") for k, (name, _) in enumerate(functions)]
    out += ["};", "", "#define ML_CORE_COUNT %d" % len(functions),
            "static const char *const ml_core_names[ML_CORE_COUNT] = {"]
    out += ["    \"%s\"%s" % (name, "," if k < len(functions) - 1 else "") for k, (name, _) in enumerate(functions)]
    out += ["};", "", "/* table slot `i` (the order of ml_core_names) set to `f`, an address R found in the library */",
            "static void ml_core_set(int i, DL_FUNC f) {", "    switch (i) {"]
    for k, (name, _) in enumerate(functions):
        out.append("        case %d: ml_core.%s = (ml_fn_%s)f; break;" % (k, name, name))
    out += ["        default: break;", "    }", "}", "",
            "/* every slot back to its absent stand-in (a library that failed the load-time check is not used) */",
            "static void ml_core_reset(void) {"]
    out += ["    ml_core.%s = ml_absent_%s;" % (name, name) for name, _ in functions]
    out += ["}", "",
            "/* every call of the template's code goes through the table (defined after the setter, which names the slots) */"]
    out += ["#define %s (*ml_core.%s)" % (name, name) for name, _ in functions]
    return "\n".join(out)


def fill(template, marks):
    """`template` with each mark (a whole line of its own, exactly once) replaced by its text."""
    lines = template.split("\n")
    for mark, text in marks.items():
        at = [i for i, line in enumerate(lines) if line == mark]
        if len(at) != 1:
            raise ValueError("r_glue: %s holds the mark %s %d times (once, on a line of its own)"
                             % (TEMPLATE.name, mark, len(at)))
        lines[at[0]] = text
    out = "\n".join(lines)
    left = re.findall(r"@ML_[A-Z_]+@", out)
    if left:
        raise ValueError("r_glue: %s holds marks no part fills: %s" % (TEMPLATE.name, ", ".join(sorted(set(left)))))
    return out


def entries(glue):
    """[(name, argument count)] of the glue's entries, in its order."""
    out = []
    for m in ENTRY.finditer(glue):
        args = " ".join(m.group(2).split())
        if args == "void":
            count = 0
        else:
            parts = [a.strip() for a in args.split(",")]
            bad = [a for a in parts if not re.fullmatch(r"SEXP \w+", a)]
            if bad:
                raise ValueError("r_glue: entry %s takes %s: every argument of an entry is one SEXP"
                                 % (m.group(1), ", ".join(bad)))
            count = len(parts)
        out.append((m.group(1), count))
    names = [n for n, _ in out]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError("r_glue: entries defined twice: %s" % ", ".join(twice))
    if not out:
        raise ValueError("r_glue: %s defines no entry (no line `SEXP ml_<name>(...) {`)" % TEMPLATE.name)
    return out


def init_c(found):
    """src/init.c of the entries."""
    protos = ["SEXP %s(%s);" % (n, ", ".join(["SEXP"] * k) if k else "void") for n, k in found]
    rows = ['    {"%s", (DL_FUNC)&%s, %d},' % (n, n, k) for n, k in found]
    return (INIT_HEAD + "\n" + "\n".join(protos) + "\n\nstatic const R_CallMethodDef call_methods[] = {\n"
            + "\n".join(rows) + "\n    {NULL, NULL, 0}};\n" + INIT_TAIL)


def r_code(text):
    """`text` (R source) with every comment and the inside of every string blanked to spaces (newlines kept), so the
    offsets and line numbers stay those of the source."""
    out = list(text)
    i, n = 0, len(text)
    quote = None
    while i < n:
        c = text[i]
        if quote is not None:
            if c == "\\" and i + 1 < n:
                out[i] = " "
                if text[i + 1] != "\n":
                    out[i + 1] = " "
                i += 2
                continue
            if c == quote:
                quote = None
            elif c != "\n":
                out[i] = " "
        elif c in "\"'`":
            quote = c
        elif c == "#":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def r_calls(text):
    """[(entry, argument count, line)] of every .Call in R source `text`."""
    code = r_code(text)
    found = []
    for m in CALL.finditer(code):
        depth, commas, i = 1, 0, m.end()
        while i < len(code) and depth > 0:
            c = code[i]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == "," and depth == 1:
                commas += 1
            i += 1
        if depth != 0:
            raise ValueError("r_glue: a .Call of %s at line %d is not closed" % (m.group(1), code.count("\n", 0, m.start()) + 1))
        found.append((m.group(1), commas, code.count("\n", 0, m.start()) + 1))
    return found


def r_sources(generated_r, repo=REPO):
    """{repo-relative path: text} of the R code that calls the glue: R/*.R with R/estimators_generated.R as rendered
    now (`generated_r`; None: the file on disk), and tests/*.R (the forms test)."""
    out = {}
    for d in R_DIRS:
        for path in sorted((repo / d).glob("*.R")):
            out[str(path.relative_to(repo))] = path.read_text()
    if generated_r is not None:
        out[GENERATED_R] = generated_r
    return out


def call_problems(found, sources, also_called=()):
    """The problems of the CALL CHECK (module note), one line each. `also_called`: entry names called elsewhere (the
    R/estimators_generated.R on disk when the one rendered now is from another manifest)."""
    arity = dict(found)
    problems = []
    called = set(also_called)
    for rel, text in sorted(sources.items()):
        for name, count, line in r_calls(text):
            called.add(name)
            if name not in arity:
                problems.append("%s:%d calls C_%s, which src/mojolearn_glue.c does not define" % (rel, line, name))
            elif count != arity[name]:
                problems.append("%s:%d calls C_%s with %d arguments; the entry takes %d"
                                % (rel, line, name, count, arity[name]))
    for name, _ in found:
        if name not in called:
            problems.append("src/mojolearn_glue.c entry %s is called by no R code (R/, tests/): delete it"
                            % name)
    return problems


def render_glue(manifest, generated_r, repo=REPO):
    """{GLUE: text, INIT: text} from the template and `manifest`; `generated_r` R/estimators_generated.R as rendered in
    the same run (the CALL CHECK reads it). ValueError on a problem (module note)."""
    template = TEMPLATE.read_text()
    # (the header's C API version against the manifest's: @ML_ABI_CHECK@'s #if, at compile time, over the
    # package's own mojolearn_core_api.h made from the header's model)
    data = core_header_model(repo)
    glue = fill(template, {"@ML_GENERATED@": GENERATED, "@ML_ABI_CHECK@": abi_check(manifest),
                           "@ML_CORE_TABLE@": core_table(core_functions(data, template)),
                           "@ML_WORDS@": words(manifest)})
    found = entries(glue)
    sources = r_sources(generated_r, repo)
    disk = repo / GENERATED_R
    also = [n for n, _, _ in r_calls(disk.read_text())] if disk.exists() else []
    problems = call_problems(found, sources, also)
    if problems:
        raise ValueError("r_glue: the R code's .Call sites and the glue's entries differ:\n  " + "\n  ".join(problems))
    return {GLUE: glue, INIT: init_c(found), API_HEADER: api_header(data, manifest)}
