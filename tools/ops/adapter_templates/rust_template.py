# SPDX-License-Identifier: Apache-2.0
"""THE RUST TEMPLATE (tools/ops/gen_adapters.py --lang rust; lane A-RUST, 2026-12-06).

Writes, from capi/mojolearn_api.json, capi/tests/conformance.json and capi/tests/function_conformance.json (the three
files gen_adapters.py passes: `render(manifest, conformance, function_conformance=)`, the function cases INLINE, lane
P3-W1B) and the C header capi/mojolearn_core.h with the capi/mojolearn_estimators.h it includes:

    rust/mojolearn-sys/src/lib.rs        the raw `extern "C"` declaration of EVERY function of the header and every
                                         #define of both headers as a constant (no bindgen dependency, nothing
                                         generated at build time; rust/mojolearn-sys/build.rs only links)
    rust/mojolearn/src/estimators.rs     per offered estimator: a struct over the runtime's `Estimator`, a builder
                                         with one setter per parameter (only the ones set are sent), one typed method
                                         per offered method, one typed accessor per fitted attribute
    rust/mojolearn/src/functions.rs      per served function: a wrapper taking the required arrays and parameters and
                                         a call builder for the optional ones, one Rust module per public module
    rust/mojolearn/src/constants.rs      the public constants, typed where one Rust type holds them, else as the
                                         runtime's `ConstValue` table
    rust/mojolearn/tests/generated/conformance_cases.rs
                                         the conformance cases as Rust data: tests/conformance.rs replays them with
                                         no dependency (no serde_json)

The runtime (rust/mojolearn/src/runtime.rs) is hand-written and generic; this template knows Rust's IDIOM only.

THE NAMING RULE (one rule; a collision is refused here in words, never renamed silently):
  - an estimator struct is the Python class name as it is (`KMeans`), its builder that name + `Builder`;
  - a parameter setter, a method and an attribute accessor are the Python name in lower case (`copy_X` -> `copy_x`,
    `coef_` -> `coef_`), with `_` appended to a Rust keyword (`type` -> `type_`); the key sent to the core is the
    Python name exactly;
  - a method takes its arguments in the manifest's `positional` order (Python's: X, then y where the schema lists
    it; Python's ignored y=None is no argument, sample weights and keywords go by name in `Options`);
  - a method also gets `<name>_with` (taking `Options`: sample weights and the method's keywords) when it takes
    sample weights or keywords, and `<name>_into` (writing the caller's buffer) when it gives rows of numbers;
  - a function is its Python name in lower case in the module of its public path (`metrics.r2_score` ->
    `functions::metrics::r2_score`), its call builder the CamelCase of the name (`R2Score`); a module path segment
    is lower case; a constant keeps its Python name (`constants::astro::GM_EARTH`);
  - every name above goes through the one name rule of every adapter (adapter_templates/names.py, lane
    adapter-names): a dot of a class-scoped function and any other non-identifier character become `_`
    (`LanguageModelTrainer.parameter_registry` -> `languagemodeltrainer_parameter_registry`, call builder
    `LanguageModelTrainerParameterRegistry`), and the docs of a renamed function or constant give its core name;
    `identifiers(plans)` answers every emitted name for tools/ops/check_adapter_names.py;
  - a C function and a #define keep their C names.

What is not offered (offer.py's rules, plus what Rust has no form for here) is listed with its reason in the header
of the generated file; a value form, header form or name the template cannot express raises TemplateError.
Reads a few files and writes five text files: serial by nature (well under a second).

ABI 11 (lane W2-GEN, sub-lane T-CR; every manifest key read with .get() and a default, so an older manifest renders as
before): the call forms of offer.call_form ("result": every output of a several-output, keyword-sized or X-less method
read from the RESULT by name, as [`Outputs`] in the outputs' order; "names": get_feature_names_out as Vec<String>); a
method's public name (offer.public_name); the array-valued keyword inputs (offer.KEYWORD_INPUTS: exog, lengths,
classes) by name in `Options` (Rust has no default arguments, so the keywords Python takes by position stay by name
too); "result_object" (a struct of the attribute reads the method returns), "compose" attributes (a struct of reads),
"none" attributes (Value::None), "dtype_from_block" attributes (read as stored), "state" attributes (estimators of ITS
class, mojolearn_estimator_class); "construct_input": "data" (the builder's `build(data)` fits); "model_file" /
"model_format" (save / load only where the core serves the class's model file; MODEL_FORMAT); the protocol "call" as
`call`; a function parameter's "dst_of" (out=: a builder method taking the caller's `&mut [T]`); array lists ("list" /
"named"); the top-level "package_version" (PACKAGE_VERSION). What Rust cannot express is LEFT with its reason.

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (plan.build_plans) and this
module reads only plans: the shared reason and method rule, call forms, positional order as stated, held / delivered
arrays, attribute answers, named constructors and fills are the plan's; Rust's own form rule (`method_kind`) reads
method plans. The helpers a test hands a manifest (estimators_text, functions_text, cases_text, method_kind) plan it
first.
"""
import re
from pathlib import Path

from adapter_templates import plan
# THE ONE NAME RULE (lane adapter-names): every Rust identifier of a manifest name goes through name_rule.ident("rust",
# ...) by rust_ident / type_ident / camel / the constant name below (imported under this name: `names` is the local
# Names table of many functions here)
from adapter_templates import names as name_rule


def _plans_of(x):
    """The plans: `x` itself, or the plans of a manifest (a test hands the helpers a manifest)."""
    return x if "words" in x else plan.build_plans(x)


def _method_of(m):
    """A method plan, or the plan of a manifest method (a test hands one over)."""
    return m if "call_form_known" in m else plan.method_plan(m)

LANG = "rust"
REPO = Path(__file__).resolve().parents[3]
CORE_H = REPO / "src" / "capi" / "mojolearn_core.h"
ESTIMATORS_H = REPO / "src" / "capi" / "mojolearn_estimators.h"

SYS_OUT = "rust/mojolearn-sys/src/lib.rs"
EST_OUT = "rust/mojolearn/src/estimators.rs"
FN_OUT = "rust/mojolearn/src/functions.rs"
CONST_OUT = "rust/mojolearn/src/constants.rs"
CASES_OUT = "rust/mojolearn/tests/generated/conformance_cases.rs"

GENERATED = "GENERATED by tools/ops/gen_adapters.py --lang rust (tools/ops/adapter_templates/rust_template.py); do not edit."


class TemplateError(ValueError):
    """An item the Rust template cannot express (rule zero: refused in words, never dropped)."""


# ---- Rust's words ----------------------------------------------------------------------------------------------

# Rust's strict and reserved keywords: the one table of them is names.RESERVED["rust"] (lane adapter-names)
KEYWORDS = name_rule.RESERVED["rust"]

#: the names the runtime exports at the crate root (src/lib.rs): an estimator struct may not take one
RUNTIME_NAMES = {"ArrayData", "ArrayElement", "DateTimes", "PACKAGE_VERSION", "SCHEMA_HASH",
                 "ArrayRef", "Attribute", "Column", "ConstValue", "Device", "Dict", "Element", "Error",
                 "ErrorKind", "Estimator", "FunctionOutput", "Labels", "Layout", "Matrix", "MatrixView",
                 "MatrixViewMut", "MethodInfo", "Mode", "NdArray", "Nested", "Options", "Output", "Outputs",
                 "PackedText", "ParamValue", "Params", "Result", "SavedState", "SparseIndex", "SparseMatrix",
                 "SparseOutput",
                 "StateRef", "Target", "TextLabels", "Value", "Vendor", "View", "Warning", "WarningCategory",
                 # lane forms-a (wave 4): a container's item, the float32 buffer shared with the core
                 "Item", "SharedF32",
                 # lane forms-c: THE TABLE X (runtime.rs; exported at the crate root by src/lib.rs)
                 "Table", "TableColumn", "CodeElement"}
#: the methods every generated estimator struct has (a manifest method or attribute may not take one)
STRUCT_RESERVED = {"builder", "digest", "warnings", "as_estimator", "as_estimator_mut", "into_estimator", "close",
                   "devices", "modes", "save_state", "restore_state",
                   # pass 3 wave 1 (W1C-GEN reserved them; lane A3-RUST gives them): the ABI 10 entries' methods
                   "training_digest", "numeric_mode_used", "vendor_used", "save", "save_to", "load", "load_from",
                   "clone", "clone_unfitted", "attribute_shape", "result",
                   # W2-GEN T-CR (ABI 11): the model-file words of each struct
                   "MODEL_FORMAT", "HAS_MODEL_FILE"}
#: Python's protocol methods (the manifest's "protocol") in Rust's idiom: __len__ -> len (and is_empty, which clippy
#: asks beside a len), __iter__ -> items, __getitem__ -> get, __call__ -> call (W2-GEN T-CR)
PROTOCOL = {"len": "len", "iter": "items", "getitem": "get", "call": "call",
            # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit) as Rust's `set` naming (no
            # IndexMut over a core-held value): a named method, its keywords through the options
            "setitem": "set_item"}
#: the methods every builder has
BUILDER_RESERVED = {"set", "build"}
#: the methods every function call builder has
CALL_RESERVED = {"keyword", "call"}

#: the C functions the hand-written runtime calls: the header must declare each one
RUNTIME_CALLS = ["mojolearn_core_abi_version", "mojolearn_core_schema_hash", "mojolearn_core_last_error",
                 "mojolearn_core_column", "mojolearn_member_free", "mojolearn_member_capabilities",
                 "mojolearn_member_digest", "mojolearn_member_fit", "mojolearn_member_call",
                 "mojolearn_estimator_new_with_handles", "mojolearn_estimator_method",
                 "mojolearn_estimator_method_output", "mojolearn_estimator_attribute_info",
                 "mojolearn_estimator_attribute", "mojolearn_estimator_attribute_items",
                 "mojolearn_estimator_attribute_item", "mojolearn_member_call_named", "mojolearn_estimator_set_params",
                 "mojolearn_estimator_get_param", "mojolearn_estimator_folds",
                 "mojolearn_estimator_notice", "mojolearn_function_find", "mojolearn_function_describe",
                 "mojolearn_function_output", "mojolearn_function_outputs", "mojolearn_function_call",
                 "mojolearn_result_get", "mojolearn_result_shape", "mojolearn_result_free",
                 # ABI 10 (lane A3-RUST)
                 "mojolearn_core_version", "mojolearn_member_training_digest", "mojolearn_member_used",
                 "mojolearn_model_save", "mojolearn_model_load", "mojolearn_model_format", "mojolearn_estimator_clone",
                 "mojolearn_estimator_attribute_shape", "mojolearn_estimator_result",
                 "mojolearn_estimator_get_param_items", "mojolearn_estimator_describe", "mojolearn_result_count",
                 "mojolearn_result_name",
                 # ABI 11 (lane W2-GEN T-CR; AUDIT-W2-GEN: a RESULT's warnings)
                 "mojolearn_estimator_class", "mojolearn_result_notice",
                 # ABI 12 (lane CORE-VERIFY): the verify inside the core (runtime.rs `verify_columns`)
                 "mojolearn_verify_run", "mojolearn_verify_coverage",
                 # ABI 14 (lane wire5-gen, WIRE_MOVE_CONTRACT.md A1): the state blob and the class-checked load
                 "mojolearn_state_save", "mojolearn_state_load", "mojolearn_model_load_as",
                 # ABI 14 (lane adapters2): the one-call construction, the presented forms, the device word
                 "mojolearn_estimator_new_with_block", "mojolearn_member_output_form",
                 "mojolearn_estimator_attribute_form", "mojolearn_device_word"]


def rust_ident(name, where, kind="method"):
    """A method, setter, attribute, field, argument, function or module name: the Python name in lower case, through
    the one name rule (names.ident, lane adapter-names): a dot (a class-scoped function, `Class.method`) or any other
    non-identifier character becomes `_`, a leading digit takes `n`, a keyword takes `_` (`type` -> `type_`; never
    r#name, which self / Self / super / crate have no form of). `where` names the place for the caller's words."""
    return name_rule.ident("rust", str(name).lower(), kind)


def type_ident(name, where):
    """A struct or builder name: the Python class name as it is, through the one name rule (names.ident); a name that
    is not then CamelCase ([A-Z][A-Za-z0-9]*) is refused in words."""
    s = name_rule.ident("rust", str(name), "type")
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", s):
        raise TemplateError("%s: %r is no Rust type name (the naming rule keeps a Python class name as it is: "
                            "[A-Z][A-Za-z0-9]*)" % (where, name))
    return s


def camel(name, where):
    """A function's call builder: the CamelCase of its name after the one name rule's plain step (r2_score -> R2Score;
    a class-scoped LanguageModelTrainer.parameter_registry -> LanguageModelTrainerParameterRegistry)."""
    return type_ident("".join(p[:1].upper() + p[1:] for p in name_rule.plain("rust", name).split("_") if p), where)


def constant_ident(name, where):
    """A constant's name: the Python name as it is (case kept: GM_EARTH), through the one name rule (names.ident)."""
    return name_rule.ident("rust", str(name), "constant")


def renamed_doc(core, emitted, pad, name=None):
    """The doc lines of a definition whose Rust name is not its name (`name`, default `core`) in lower case (a dot, a
    keyword, any other rename of the name rule): names.renamed_doc of `core` (its full path), so the generated docs
    give its core name. [] otherwise."""
    if emitted == str(core if name is None else name).lower():
        return []
    return ["%s///" % pad, "%s/// %s" % (pad, name_rule.renamed_doc(core, emitted))]


def rust_str(text):
    """A Rust string literal (valid UTF-8 kept as it is; control characters escaped)."""
    out = ['"']
    for ch in str(text):
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append("\\u{%x}" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def c_lit(text, where="a C string"):
    """A `c"..."` literal (a `&'static CStr`)."""
    if "\x00" in str(text):
        raise TemplateError("%s: %r holds a NUL byte, which a C string cannot carry" % (where, text))
    return "c" + rust_str(text)


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def rust_i64(v, where="a value"):
    if not is_int(v) or not -(2 ** 63) <= v < 2 ** 63:
        raise TemplateError("%s: %r is no int64" % (where, v))
    return str(v)


def rust_f64(v, where="a value"):
    if not is_num(v):
        raise TemplateError("%s: %r is no number" % (where, v))
    v = float(v)
    if v != v:
        return "f64::NAN"
    if v == float("inf"):
        return "f64::INFINITY"
    if v == float("-inf"):
        return "f64::NEG_INFINITY"
    text = repr(v)
    return text if ("." in text or "e" in text) else text + ".0"


def f64s(values, where="a value"):
    return ", ".join(rust_f64(v, where) for v in values)


def doc(text, indent="", mark="///"):
    """Doc comment lines; each line is stripped, so no line becomes an indented (doctest) code block."""
    out = []
    for raw in str(text).replace("\r", "").split("\n"):
        out.append(("%s%s %s" % (indent, mark, raw.strip())).rstrip())
    return out


def py_repr(v):
    """A default as Python writes it (None, True, 'auto', (0.0, 1.0))."""
    if isinstance(v, list):
        return "(%s)" % ", ".join(py_repr(x) for x in v) if len(v) != 1 else "(%s,)" % py_repr(v[0])
    if isinstance(v, dict):
        return "{%s}" % ", ".join("%s: %s" % (py_repr(k), py_repr(x)) for k, x in v.items())
    return repr(v)


def default_shown(p):
    if p["has_default_number"]:
        return {"inf": "inf", "-inf": "-inf", "nan": "nan"}.get(str(p["default_number"]), str(p["default_number"]))
    return py_repr(p.get("default"))


# ---- THE -sys CRATE: the header's functions and #defines ------------------------------------------------------------

C_BASE = {"int64_t": "i64", "double": "f64", "char": "c_char", "void": "c_void"}
C_TOKEN = re.compile(r"const|\*|[A-Za-z_][A-Za-z0-9_]*")
PROTOTYPE = re.compile(r"^int64_t\s+(mojolearn_[a-z0-9_]+)\s*\((.*)\)\s*;$", re.S)
DEFINE = re.compile(r"^#define\s+([A-Za-z_][A-Za-z0-9_]*)(\(([A-Za-z_][A-Za-z0-9_]*)\))?(?:\s+(.*?))?\s*$")
#: the lines of a header that declare nothing: its include guard, the C++ `extern "C"` block, its includes. Every
#: other line is a #define or part of a prototype, or the header is refused in words (a typedef, a struct, a function
#: pointer, a function of another return type, a conditional block: nothing is skipped silently).
STRUCTURE = re.compile(r'^(#ifndef\s+[A-Z_][A-Z0-9_]*_H|#ifdef\s+__cplusplus|#endif|extern\s+"C"\s*\{|\}'
                       r'|#include\s+"[A-Za-z0-9_.]+\.h"|#include\s+<stdint\.h>)$')


def c_param(text, where):
    """One C parameter as (Rust name, Rust type): int64_t / double values; pointers to them, char and void, each level
    *const or *mut as the C declares it (`const char *const *keys` -> `*const *const c_char`, `void *const *dsts` ->
    `*const *mut c_void`). A top-level `const` after the last `*` (`int64_t *const p`) binds the parameter itself, not
    what it points at: Rust has no form for it and needs none (the type is unchanged)."""
    text = text.strip()
    if "(" in text or ")" in text:
        raise TemplateError("%s: parameter %r is a function pointer (or has parentheses), which the Rust template "
                            "does not map" % (where, text))
    if "[" in text or "]" in text:
        raise TemplateError("%s: parameter %r is an array declarator, which the Rust template does not map "
                            "(declare it as a pointer)" % (where, text))
    if re.sub(r"const|\*|[A-Za-z_][A-Za-z0-9_]*|\s", "", text):
        raise TemplateError("%s: parameter %r has a form the Rust template does not map" % (where, text))
    tokens = C_TOKEN.findall(text)
    if len(tokens) < 2 or tokens[-1] in ("const", "*"):
        raise TemplateError("%s: parameter %r has no name" % (where, text))
    name, tokens = tokens[-1], tokens[:-1]
    i, const = 0, False
    if tokens[0] == "const":
        const, i = True, 1
    # a pointer to another struct of the header (ABI 15: `const mojolearn_column *pieces` in mojolearn_table): the
    # -sys crate declares every header struct under its C name, so the field's type is that name
    is_struct = i < len(tokens) and re.fullmatch(r"mojolearn_[a-z0-9_]+", tokens[i]) and "*" in tokens[i + 1:]
    if i >= len(tokens) or (tokens[i] not in C_BASE and not is_struct):
        raise TemplateError("%s: parameter %r has a type the Rust template does not map (%s)"
                            % (where, text, ", ".join(sorted(C_BASE))))
    base = tokens[i]
    ty = C_BASE.get(base, base)
    i += 1
    stars = 0
    while i < len(tokens):
        if tokens[i] != "*":
            raise TemplateError("%s: parameter %r has a form the Rust template does not map" % (where, text))
        ty = ("*const " if const else "*mut ") + ty
        const, stars, i = False, stars + 1, i + 1
        if i < len(tokens) and tokens[i] == "const":
            const, i = True, i + 1
    if base in ("void", "char") and stars == 0:
        raise TemplateError("%s: parameter %r is a %s value, which C does not pass" % (where, text, base))
    return rust_ident(name, where), ty


def clean_comment(text):
    """The doc lines of one comment (`/* ... */` or `// ...`): the marks and each line's leading `*` removed."""
    text = text.strip()
    if text.startswith("//"):
        text = text[2:]
    else:
        text = text[2:-2]  # "/*" ... "*/"
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("*"):
            line = line[1:].strip()
        out.append(line)
    while out and not out[0]:
        out.pop(0)
    while out and not out[-1]:
        out.pop()
    return out


def split_header(text, where):
    """(code lines, {last line of a comment: its doc lines}) of a header: every comment, wherever it stands (its own
    lines, after code, between two arguments of a prototype), is replaced by spaces in the code with its newlines kept,
    so line numbers hold; a string literal (a #define's value, `extern "C"`) is kept whole, so a comment mark inside
    it stays text. A comment or string that does not end is refused in words."""
    code, docs = [], {}
    i, n, line = 0, len(text), 0
    while i < n:
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise TemplateError("%s:%d: a comment that does not end" % (where, line + 1))
            body = text[i:j + 2]
            line += body.count("\n")
            docs[line] = clean_comment(body)
            code.append("".join(ch if ch == "\n" else " " for ch in body))
            i = j + 2
        elif text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            docs[line] = clean_comment(text[i:j])
            code.append(" " * (j - i))
            i = j
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] not in '"\n':
                j += 2 if text[j] == "\\" else 1
            if j >= n or text[j] != '"':
                raise TemplateError("%s:%d: a string literal that does not end on its line" % (where, line + 1))
            code.append(text[i:j + 1])
            i = j + 1
        else:
            if text[i] == "\n":
                line += 1
            code.append(text[i])
            i += 1
    return "".join(code).split("\n"), docs


#: `typedef struct NAME {` opening a struct of the header (ABI 10: mojolearn_sparse, the sparse descriptor)
STRUCT_OPEN = re.compile(r"^typedef\s+struct\s+(mojolearn_[a-z0-9_]+)\s*\{$")


def struct_fields(text, where):
    """The fields [(Rust name, Rust type)] of one field declaration of a struct (`int64_t rows, cols;`,
    `const void *data;`): the first declarator carries the type, each later one (after a comma) takes the same base
    type with its own stars. Mapped as c_param maps a parameter (int64_t / double values, pointers as declared)."""
    text = text.strip()
    if not text.endswith(";") or text.count(";") != 1:
        raise TemplateError("%s: a struct field the Rust template does not map: %s" % (where, text))
    parts = [p.strip() for p in text[:-1].split(",")]
    first = c_param(parts[0], where)
    tokens = C_TOKEN.findall(parts[0])
    base = " ".join(t for t in tokens[:-1] if t != "*")  # `const void`, `int64_t`: the type without its stars
    out = [first]
    for p in parts[1:]:
        out.append(c_param("%s %s" % (base, p), where))
    return out


def parse_header(path):
    """(functions [(name, [(param, type)], doc lines)], defines [(form, name, value, doc lines)], structs [(name,
    [(field, type, doc lines)], doc lines)]) of one header, in order. A comment ending on the line before a
    prototype, a #define or a struct is its doc; a prototype right after another shares its doc
    (mojolearn_function_count / _name). A prototype may span lines and carry comments between its arguments. A
    struct's field takes the comments that end on its lines up to the next field (`int64_t nnz; /* ... */`). Every
    line that is not a #define, a prototype, a struct or the header's structure (STRUCTURE) is refused in words: the
    template never emits a declaration it did not read, and never skips one it does not know."""
    where = path.name
    lines, docs = split_header(path.read_text(), where)
    functions, defines, structs = [], [], []
    proto, proto_start, proto_doc = None, -1, None
    last_doc, last_end = None, -2
    struct = None  # (name, [(line, field declaration)], doc lines, first line) while inside a struct
    for n, line in enumerate(lines):
        s = line.strip()
        if struct is not None:
            # ABI 10: the header's struct (`typedef struct mojolearn_sparse { ... } mojolearn_sparse;`, the sparse
            # descriptor), mapped field by field into a #[repr(C)] struct of the -sys crate (lane A3-RUST)
            name, decls, sdoc, start = struct
            if not s:
                continue
            m = re.fullmatch(r"\}\s*([a-z0-9_]+)\s*;", s)
            if m:
                if m.group(1) != name:
                    raise TemplateError("%s:%d: struct %s is typedef'd as %s; the Rust template maps a struct named "
                                        "as its typedef only" % (where, n + 1, name, m.group(1)))
                fields = []
                for i, (fline, decl) in enumerate(decls):
                    nxt = decls[i + 1][0] if i + 1 < len(decls) else n
                    fdoc = []
                    for k in range(fline, nxt):
                        fdoc += docs.get(k, [])
                    for fname, ftype in struct_fields(decl, "%s:%d" % (where, fline + 1)):
                        fields.append((fname, ftype, fdoc))
                taken = [f[0] for f in fields]
                if not fields or len(set(taken)) != len(taken):
                    raise TemplateError("%s:%d: struct %s has no fields or two of one name" % (where, start + 1, name))
                structs.append((name, fields, sdoc))
                struct = None
                continue
            if decls and not decls[-1][1].endswith(";"):
                decls[-1] = (decls[-1][0], decls[-1][1] + " " + s)
            else:
                decls.append((n, s))
            continue
        if proto is None and s.startswith("typedef"):
            m = STRUCT_OPEN.match(s)
            if not m:
                raise TemplateError("%s:%d: a typedef the Rust template does not map (only `typedef struct "
                                    "mojolearn_x {` ... `} mojolearn_x;`): %s" % (where, n + 1, s))
            struct = (m.group(1), [], docs.get(n - 1) or [], n)
            continue
        if proto is not None:
            proto.append(s)
        elif not s:
            continue
        elif s.startswith("#"):
            if s.endswith("\\"):
                raise TemplateError("%s:%d: a preprocessor line continued with a backslash, which the Rust template "
                                    "does not map: %s" % (where, n + 1, s))
            if s.startswith("#define"):
                d = parse_define(s, docs.get(n - 1), where)
                if d is not None:
                    defines.append(d)
            elif not STRUCTURE.match(s):
                raise TemplateError("%s:%d: a preprocessor line the Rust template does not map: %s" % (where, n + 1, s))
            continue
        elif STRUCTURE.match(s):
            continue
        else:
            # a declaration starts here: everything up to its `;` is one prototype, or it is refused
            proto, proto_start = [s], n
            proto_doc = docs.get(n - 1) or (last_doc if last_end == n - 1 else None)
        if ";" in s:
            text = " ".join(proto)
            if not text.endswith(";") or text.count(";") != 1:
                raise TemplateError("%s:%d: a declaration the Rust template does not map (one prototype per "
                                    "statement, nothing after its `;`): %s" % (where, proto_start + 1, text))
            functions.append(finish_prototype(text, proto_doc, "%s:%d" % (where, proto_start + 1)))
            last_doc, last_end, proto = proto_doc, n, None
    if proto is not None:
        raise TemplateError("%s:%d: the header ends inside a declaration" % (where, proto_start + 1))
    if struct is not None:
        raise TemplateError("%s:%d: the header ends inside struct %s" % (where, struct[3] + 1, struct[0]))
    return functions, defines, structs


def finish_prototype(text, doc_lines, where):
    m = PROTOTYPE.match(text)
    if not m:
        raise TemplateError("%s: a declaration the Rust template does not map (every function of the header returns "
                            "int64_t and is named mojolearn_*: no typedef, struct, function pointer or other return "
                            "type): %s" % (where, text))
    name, params = m.group(1), m.group(2).strip()
    mapped = [] if params in ("", "void") else [c_param(p, name) for p in params.split(",")]
    taken = [p[0] for p in mapped]
    if len(set(taken)) != len(taken):
        raise TemplateError("%s: %s gives two parameters one Rust name (%s)" % (where, name, ", ".join(taken)))
    return name, mapped, doc_lines or []


def parse_define(s, doc_lines, where):
    m = DEFINE.match(s)
    if not m:
        raise TemplateError("%s: a #define the Rust template does not map: %s" % (where, s))
    name, arg, value = m.group(1), m.group(3), m.group(4)
    doc_lines = doc_lines or []
    if arg:
        mm = re.fullmatch(r"\(\(int64_t\)\(%s\)\s*<<\s*([A-Z_][A-Z0-9_]*)\)" % re.escape(arg), value or "")
        if not mm:
            raise TemplateError("%s: the macro %s has a form the Rust template does not map (only "
                                "((int64_t)(arg) << SHIFT)): %s" % (where, name, s))
        return ("shift", name, (rust_ident(arg, name), mm.group(1)), doc_lines)
    if value is None:
        if name.endswith("_H"):
            return None  # an include guard
        raise TemplateError("%s: #define %s has no value" % (where, name))
    if re.fullmatch(r"-?\d+(LL)?", value):
        return ("int", name, int(value[:-2] if value.endswith("LL") else value), doc_lines)
    # ABI 14 (MOJOLEARN_NONE_NAN_BITS 0x7FF800004E4F4E45ULL): an unsigned 64-bit hex word with its suffix, as a u64
    mh = re.fullmatch(r"0[xX]([0-9A-Fa-f]{1,16})(ULL|ull|UL|ul|U|u)?", value)
    if mh:
        return ("u64", name, int(mh.group(1), 16), doc_lines)
    if re.fullmatch(r'"[^"\\]*"', value):
        return ("str", name, value[1:-1], doc_lines)
    if re.fullmatch(r"[A-Z_][A-Z0-9_]*", value):
        return ("alias", name, value, doc_lines)
    raise TemplateError("%s: #define %s has a value the Rust template does not map: %s" % (where, name, value))


def sys_text(words):
    """`words`: the plans' core words (the ABI version and schema hash the headers must match)."""
    functions, defines, structs = [], [], []
    for path in (CORE_H, ESTIMATORS_H):
        f, d, s = parse_header(path)
        functions += f
        defines += d
        structs += s
    names = [d[1] for d in defines] + [f[0] for f in functions] + [s[0] for s in structs]
    seen = set()
    for n in names:
        if n in seen:
            raise TemplateError("the headers declare %s twice" % n)
        seen.add(n)
    ints = {d[1]: d[2] for d in defines if d[0] == "int"}
    for d in defines:
        # an alias is emitted as an i64 constant: it must name an integer #define declared before it (a text #define,
        # a macro or a function would give a constant of the wrong type)
        if d[0] == "alias":
            if d[2] not in ints:
                raise TemplateError("#define %s names %s, which is no integer #define of the headers (declared "
                                    "before it)" % (d[1], d[2]))
            ints[d[1]] = ints[d[2]]
        if d[0] == "shift" and d[2][1] not in ints:
            raise TemplateError("the macro %s shifts by %s, which is no integer #define" % (d[1], d[2][1]))
    # the header wins over the manifest; generation stops when they are of different builds
    if ints.get("MOJOLEARN_CORE_ABI_VERSION") != words["abi_version"]:
        raise TemplateError("capi/mojolearn_core.h is ABI %s and capi/mojolearn_api.json ABI %s: the header wins; "
                            "rerun python3 tools/ops/gen_member_schema.py" % (ints.get("MOJOLEARN_CORE_ABI_VERSION"),
                                                                             words["abi_version"]))
    if ints.get("MOJOLEARN_SCHEMA_HASH") != int(words["schema_hash"]):
        raise TemplateError("capi/mojolearn_estimators.h is of schema %s and capi/mojolearn_api.json of %s: rerun "
                            "python3 tools/ops/gen_member_schema.py" % (ints.get("MOJOLEARN_SCHEMA_HASH"),
                                                                       words["schema_hash"]))
    declared = {f[0] for f in functions}
    missing = [c for c in RUNTIME_CALLS if c not in declared]
    if missing:
        raise TemplateError("rust/mojolearn/src/runtime.rs calls %s, which capi/mojolearn_core.h does not declare"
                            % ", ".join(missing))
    typed = [ty for _, params, _ in functions for _, ty in params] + [f[1] for s in structs for f in s[1]]
    uses = sorted({t for ty in typed for t in ("c_char", "c_void") if t in ty}
                  | ({"CStr"} if any(d[0] == "str" for d in defines) else set()))
    out = ["// SPDX-License-Identifier: Apache-2.0",
           "//! " + GENERATED,
           "//! From capi/mojolearn_core.h and capi/mojolearn_estimators.h: every function of the header as an",
           "//! `extern \"C\"` declaration and every #define of both headers as a constant, with the header's",
           "//! comments as their docs. Calling a function is `unsafe`: the caller keeps the header's rules (buffers",
           "//! of the sizes it states, NUL-terminated strings, live handles, the threads rule); the safe crate",
           "//! `mojolearn` keeps them in its runtime. build.rs links the library (MOJOLEARN_LIB_DIR,",
           "//! MOJOLEARN_RUNTIME_LIB_DIR, MOJOLEARN_LIB_NAME) and generates nothing.",
           "#![no_std]",
           "#![deny(missing_docs)]",
           "// the C names are kept as the header writes them (MOJOLEARN_X_STEPS is a function-like macro)",
           "#![allow(non_snake_case)]",
           "// generated declarations: one form per C declaration, not written for a reader of lints",
           "#![allow(clippy::all)]",
           ""]
    if uses:
        out += ["use core::ffi::{%s};" % ", ".join(uses), ""]
    out += ["/// The core library this crate linked: `mojolearn_core` (the CPU column) or",
            "/// `mojolearn_core_<target>_<identical|fast>` (MOJOLEARN_LIB_NAME at build time).",
            'pub const LINKED_LIBRARY: &str = env!("MOJOLEARN_LINKED_LIBRARY");', ""]
    for form, name, value, doc_lines in defines:
        out += doc("\n".join(doc_lines)) if doc_lines else ["/// `#define %s` of the header." % name]
        if form == "int":
            out.append("pub const %s: i64 = %s;" % (name, rust_i64(value, name)))
        elif form == "u64":
            out.append("pub const %s: u64 = 0x%016X;" % (name, value))
        elif form == "str":
            out.append("pub const %s: &CStr = %s;" % (name, c_lit(value, name)))
        elif form == "alias":
            out.append("pub const %s: i64 = %s;" % (name, value))
        else:
            arg, shift = value
            out.append("pub const fn %s(%s: i64) -> i64 {" % (name, arg))
            out.append("    %s << %s" % (arg, shift))
            out.append("}")
    for name, fields, doc_lines in structs:
        # a struct of the header as Rust lays it out: #[repr(C)], every field of its C type in the header's order
        # (lane A3-RUST); a `<NAME>_WORDS` #define of the header (MOJOLEARN_SPARSE_WORDS) is checked against its size
        # when the crate compiles
        out += [""] + (doc("\n".join(doc_lines)) if doc_lines else ["/// `struct %s` of the header." % name])
        out += ["#[repr(C)]", "#[derive(Clone, Copy, Debug)]", "#[allow(non_camel_case_types)]",
                "pub struct %s {" % name]
        for fname, ftype, fdoc in fields:
            out += doc("\n".join(fdoc), "    ") if fdoc else ["    /// `%s` of the header." % fname]
            out.append("    pub %s: %s," % (fname, ftype))
        out.append("}")
        words = name.upper() + "_WORDS"
        if words in ints:
            out += ["const _: () = assert!(core::mem::size_of::<%s>() == %s as usize * 8);" % (name, words)]
    out += ["", 'extern "C" {']
    for name, params, doc_lines in functions:
        out += doc("\n".join(doc_lines), "    ") if doc_lines else ["    /// `%s` of the header." % name]
        out.append("    pub fn %s(%s) -> i64;" % (name, ", ".join("%s: %s" % p for p in params)))
    out.append("}")
    return "\n".join(out) + "\n"


# ---- what the Rust adapter offers -------------------------------------------------------------------------------

ELEMENTS = {"F32": "f32", "F64": "f64", "I32": "i32", "I64": "i64"}
#: the case array dtypes tests/conformance.rs hands as given (gen_function_schema.py CASE_C_TYPES less BF16, which the
#: crate has no element type for); an expectation may name any of CASE_C_TYPES' words
CASE_ARRAY_DTYPES = {"F32", "F64", "I32", "I64", "U8", "U32", "I8", "C64", "C128", "TEXT"}
CASE_EXPECT_DTYPES = CASE_ARRAY_DTYPES | {"BF16"}


def output_type(m):
    """The Rust type a method's rows are given as: "labels" (a classifier's labels), an element type, or None."""
    if m["output"].get("role") == "class_codes" or m["output"].get("dtype") == "labels":
        return "labels"
    return ELEMENTS.get(m["output"].get("dtype"))


#: the inputs a Rust method passes: X (a matrix, a sparse descriptor or a rank-3 batch), y, sample weights, and
#: partial_fit's `classes` (ABI 10: "its `classes` (labels) travels as the partial_fit keyword `classes`", through
#: `Options::keyword`)
RUST_INPUTS = {"X", "y", "sample_weight"} | set(plan.KEYWORD_INPUTS)


def x_input(m):
    return next((i for i in m["inputs"] if i["name"] == "X"), None)


def method_kind(m):
    """(kind, detail, None) for a method the Rust adapter offers, or (None, None, reason) (lane A3-RUST: every form the
    header serves; what it leaves out names the header's missing word). kind: fit, partial, fit_rows, fit_result, rows,
    rows_y, scalar, result, names; detail: the rows' element type or "labels". W2-GEN T-CR (ABI 11): offer.call_form
    decides the RESULT form (several outputs, data-sized, X-less or keyword-sized rows: every output kept in the RESULT)
    and the NAMES form; exog / lengths / classes (offer.KEYWORD_INPUTS) travel by name in `Options`."""
    if m.get("c_pending"):
        return None, None, "C path: %s" % m["c_pending"]
    m = _method_of(m)
    if m["call_form"] == "admit":
        # lane wire-gen (C59): Estimator::call_admit (the array block, a dst per tensor / int / state output, a RESULT)
        reason = plan.method_left_reason(m)
        return (None, None, reason) if reason else ("admit", None, None)
    form = m["output"]["form"]
    names = [i["name"] for i in m["inputs"]]
    other = [n for n in names if n not in RUST_INPUTS and not any(i["name"] == n and i.get("scalar")
                                                                  for i in m["inputs"])]
    if other:
        return None, None, "takes %s: the Rust runtime has no form for it in this pass" % ", ".join(other)
    x = x_input(m)
    if x is not None and x["shape"] and x["shape"].count(",") not in (1, 2):
        return None, None, "takes X of shape %s: the header passes a matrix or a rank-3 batch" % x["shape"]
    call = m["call_form"]
    if call == "names":
        # ABI 11: call_named op MOJOLEARN_OP_NAMES, keyword input_features, the RESULT's TEXT field "names"
        return "names", None, None
    if call == "result":
        if m["op"] == "PARTIAL_FIT":
            return None, None, "a partial fit answering a RESULT: call_named refuses PARTIAL_FIT"
        return ("fit_result" if m["op"] == "FIT" else "result"), None, None
    if m["op"] == "PARTIAL_FIT":
        return "partial", None, None
    if form == "self":
        if m["op"] == "FIT" and m.get("fit_output") is None:
            return "fit", None, None
        return None, None, "returns the estimator from operation %s: the header has no such call" % m["op"]
    if form == "rows":
        out = output_type(m)
        if out is None:
            return None, None, "an output of dtype %s has no Rust form here" % m["output"].get("dtype")
        # (rows without X are offer.call_form "result", served above: W2-GEN T-CR, ABI 11)
        if m["op"] == "FIT":
            # sized before the fit (mojolearn_member_outputs with MOJOLEARN_SIZE_FIT_OUTPUT): no width decided here
            return "fit_rows", out, None
        if "y" in names:
            if m["op"] != "TRANSFORM" or out == "labels":
                return None, None, "takes y for an output of rows: the header takes y for SCORE and TRANSFORM only"
            return "rows_y", out, None
        return "rows", out, None
    if form == "scalar":
        return "scalar", None, None
    return None, None, "an output of form %s has no form in the header" % form


#: lane forms-a (plan.container_of): the Rust element of one item type, and the conversion of an f64 element `%s`
RUST_ITEM = {"int": ("i64", "%s as i64"), "float": ("f64", "%s"), "bool": ("bool", "%s != 0.0")}


def container_word(x):
    """The one item word of a container read (plan item_types): "int" / "float" ("" as read: a number), "text" for a
    text read, "mixed" for several item types, None for a labels list with no item types (Rust's Labels already is the
    sequence)."""
    items = x["container_form"]["item_types"]
    if x.get("dtype") == "text" and set(items) <= {"str"}:
        return "text"
    if not items and x.get("dtype") == "labels":
        return None
    if len(set(items)) > 1:
        return "mixed"
    word = items[0] if items else "float"
    if word == "str":
        return "text"
    return word if word in ("int", "float") else "mixed"


def container_width(cf):
    """The items per row of a "rows" container: the plan's item types when there are several, else 0 (the runtime's
    rows_of: the read's columns, a vector's pairs)."""
    return len(cf["item_types"]) if len(cf["item_types"]) > 1 else 0


def rust_tuple(items):
    """The Rust tuple type of a mixed tuple's item types and the expression building it from an [f64; N] `t`."""
    tys = [RUST_ITEM.get(w, RUST_ITEM["float"])[0] for w in items]
    exprs = [RUST_ITEM.get(w, RUST_ITEM["float"])[1] % ("t[%d]" % k) for k, w in enumerate(items)]
    one = "," if len(items) == 1 else ""  # a one-item tuple's comma
    return "(%s%s)" % (", ".join(tys), one), "(%s%s)" % (", ".join(exprs), one)


def container_type(a):
    """The Rust type of an attribute presented in its container (plan.container_of; lane forms-a: Rust's Vec and
    tuples, from the same plan entry Python / Julia / R render), or None (no container, or a labels list)."""
    cf = a.get("container_form")
    if cf is None or cf["container"] not in plan.LANGUAGE_CONTAINERS:
        return None  # (lane wiring-core: records / named / ragged / labels_dict are Python's: the read kept)
    if cf["container"] == "csr":
        return "SparseOutput"
    if cf["container"] == "dict":
        items = cf["item_types"]
        key = {"int": "i64", "str": "String"}.get(items[0] if items else "", "f64")
        return "Vec<(%s, %s)>" % (key, "Estimator" if a.get("state") else "f64")
    word = container_word(a)
    if word is None:
        return None
    if word == "text":
        return "Vec<String>"
    if word == "mixed":
        ty = rust_tuple(cf["item_types"])[0]
        return "Vec<%s>" % ty if cf["rows"] else ty
    elem = RUST_ITEM[word][0]
    return "Vec<Vec<%s>>" % elem if cf["rows"] else "Vec<%s>" % elem


def container_body(a):
    """The body lines of a container attribute's accessor (container_type's form): the core's read, then its items in
    their types. Nothing computed."""
    cf = a["container_form"]
    name = c_lit(a["name"])
    if cf["container"] == "csr":
        shape = (list(cf["csr_shape"]) + ["rows", "rows"])[:2]
        return ["        self.inner.attribute_csr(%s, [%s, %s])" % (name, c_lit(shape[0]), c_lit(shape[1]))]
    if cf["container"] == "dict":
        items = cf["item_types"]
        kword = items[0] if items else ""
        keys = c_lit(cf["keys_from"])
        if kword == "str":
            read_keys = "self.inner.attribute_text(%s)?" % keys
        else:
            read_keys = "self.inner.attribute_matrix::<%s>(%s)?.into_vec()" % (
                {"int": "i64"}.get(kword, "f64"), keys)
        read_values = ("self.inner.attr_estimators(%s)?" % name if a.get("state")
                       else "self.inner.attribute_matrix::<f64>(%s)?.into_vec()" % name)
        return ["        let keys = %s;" % read_keys, "        let values = %s;" % read_values,
                "        dict_of(keys, values)"]
    word = container_word(a)
    if word == "text":
        return ["        self.inner.attribute_text(%s)" % name]
    if word == "mixed":
        n = len(cf["item_types"])
        build = rust_tuple(cf["item_types"])[1]
        if cf["rows"]:
            return ["        let rows = tuple_rows::<%d>(self.inner.attribute_matrix::<f64>(%s)?.into_vec(), %s)?;" % (
                        n, name, rust_str(a["name"])),
                    "        Ok(rows.into_iter().map(|t| %s).collect())" % build]
        return ["        let t = tuple_of::<%d>(self.inner.attribute_matrix::<f64>(%s)?.into_vec(), %s)?;" % (
                    n, name, rust_str(a["name"])),
                "        Ok(%s)" % build]
    elem = RUST_ITEM[word][0]
    if cf["rows"]:
        return ["        Ok(rows_of(self.inner.attribute_matrix::<%s>(%s)?, %d))" % (elem, name, container_width(cf))]
    return ["        Ok(self.inner.attribute_matrix::<%s>(%s)?.into_vec())" % (elem, name)]


def output_container(o):
    """(Rust type, body tail reading `outputs_`) of an admit method's one data output presented in its container
    (Session.shape a tuple of ints, learning_rates a list of floats), or None."""
    cf = o.get("container_form")
    if cf is None or cf["container"] not in ("tuple", "list") or cf["split_by"] or cf["rows"]:
        return None
    word = container_word(o)
    if word == "int":
        return "Vec<i64>", "output_wholes(&outputs_, %s)" % rust_str(o["name"])
    if word == "float":
        return "Vec<f64>", "output_reals(&outputs_, %s)" % rust_str(o["name"])
    return None


def attribute_type(a):
    """(Rust return type, runtime accessor) of a fitted attribute, or None (with the reason) when not offered."""
    answer = a["answer"]
    if answer == "class_value":
        return ("&'static str", "class_value"), None  # lane adapt2: the class's constant
    if answer == "param":
        return ("ParamValue", "param"), None  # lane adapt2: the construction value (get_param)
    if answer == "dict_keys":
        return ("Vec<(String, f64)>", "dict"), None  # lane adapt2: lack-b3 W-DICT
    if answer == "none_sentinel":
        return ("Option<Vec<Option<i64>>>", "sentinel"), None  # lane adapt2: lack-b2 W9
    if a.get("c_pending"):
        return None, "C path: %s" % a["c_pending"]
    contained = container_type(a)
    if contained is not None:
        return (contained, "container"), None  # lane forms-a (plan.container_of): attribute_rs writes the read
    if a.get("result"):
        # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name)
        return None, "a RESULT attribute (mojolearn_estimator_result): no Rust reader of its fields here yet"
    if a.get("none"):
        # ABI 11 (W2-GEN T-CR): always Python's None: no C read
        return ("Value", "none"), None
    if a.get("self"):
        # misc-b W5: Python's attribute is the estimator itself
        return ("&Self", "self"), None
    if a.get("ragged_lengths"):
        # lm1 G5: split by a lengths block the manifest names no reader of
        return None, ("a list of byte strings split by a lengths block the manifest names no reader of: read its bytes "
                      "through as_estimator()")
    if a.get("text") in ("utf8", "json"):
        # lm1 G2: a U8 attribute holding UTF-8 text / a JSON document (Rust's std has no JSON value: the document's
        # text, which serde_json parses)
        return ("String", "text"), None
    if a["compose_given"]:
        # Python's monitor_ object: a struct of the attribute reads and parameter values (attribute_rs)
        return ("compose", "compose"), None
    if a.get("state"):
        # ABI 10 (decision (d)): a handle-valued attribute, each state a new estimator this caller owns (lane A3-RUST);
        # ABI 11: each of ITS class (mojolearn_estimator_class)
        return ("Vec<Estimator>", "attr_estimators"), None
    if a.get("list"):
        return ("Vec<Matrix<f64>>", "attribute_list"), None
    if a.get("dtype_from_block"):
        # ABI 11: the dtype is the read's (F64, I64 or TEXT per call): read as stored (None: a None attribute)
        return ("Option<FunctionOutput>", "attr_stored"), None
    if a.get("dtype") == "text":
        return ("Vec<String>", "attribute_text"), None
    if a.get("dtype") == "labels":
        return ("Labels", "attribute_labels"), None
    rank = a["rank"] if a["has_rank"] else 0
    if a.get("shape_by_state") or not isinstance(rank, int) or rank == -2 or rank >= 3:
        # ABI 10 (decision (f)): the state's own rank and extents (mojolearn_estimator_attribute_shape), stored dtype
        return ("NdArray", "attr_array"), None
    served = a.get("as") or a.get("dtype")
    if rank == 0:
        if served == "BOOL":
            return ("bool", "attribute_bool"), None
        if served in ("I64", "I32", "U8"):
            return ("i64", "attribute_i64"), None
        return ("f64", "attribute_f64"), None
    if served in ELEMENTS:
        return ("Matrix<%s>" % ELEMENTS[served], "attribute_matrix"), None
    if a.get("dtype") == "U8":
        # a BYTE array is copied as stored only (capi/mojolearn_core.h, mojolearn_estimator_attribute: "a converted
        # dtype is refused"): its bytes, row-major, one 0 / 1 per element
        return ("Vec<u8>", "attribute_bytes"), None
    # a bool array stored as numbers (`as` BOOL): read as int64, converted once by the core (dst_dtype)
    return ("Matrix<i64>", "attribute_matrix"), None


def rust_estimator_reason(e):
    """offer.estimator_reason with the Rust fit forms (lane A3-RUST): a fit without X (a forecaster's fit(y), a label
    transformer's) and a fit of a rank-3 X are offered; the shared rules otherwise."""
    # (lane parity29: a PUBLIC alias is judged as its target is, offer.estimator_reason)
    if e.get("c_pending") or (e.get("alias_of") and not e.get("public_alias")) or not e.get("routed", True):
        return e["reason"]
    if e.get("role") in ("spec", "splitter"):
        return None
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    if fit is None:
        # lane wire-gen: the shared no-fit classes (predict_only, an admit family; a named constructor is rendered on
        # its class by constructors_rs)
        return e["reason"]
    kind, _, reason = method_kind(fit)
    if kind is None:
        return "fit %s" % reason
    return None


def rust_offered(plans):
    """Each offered estimator with its Rust (method, kind, detail) and (attribute, type) offers: (estimators, left).
    The shared estimator rules (the plan's reason), the method forms of this template (method_kind)."""
    out, left = [], []
    for e in plans["estimators"]:
        reason = rust_estimator_reason(e)
        if reason:
            left.append((e["name"], None, reason))
            continue
        if e["constructs"]:
            out.append(dict(e, rust_methods=[], rust_attributes=[]))  # lane wire-gen (C56): estimators_text
            continue
        # lane FIX-TEMPLATES: an estimator the naming rule cannot name is LEFT with its reason, never a raise
        try:
            type_ident(e["name"], "estimator %s" % e["name"])
        except TemplateError as why:
            left.append((e["name"], None, "Rust: %s" % why))
            continue
        if e["name"] in RUNTIME_NAMES or (e["name"] + "Builder") in RUNTIME_NAMES:
            left.append((e["name"], None, "Rust: it takes a name the runtime exports at the crate root"))
            continue
        methods = []
        for m in e["methods"]:
            kind, detail, reason = method_kind(m)
            if kind is None:
                left.append((e["name"], m["name"], "Rust: " + reason))
            else:
                methods.append((m, kind, detail))
        attrs = []
        for a in e.get("attributes", []):
            typed, reason = attribute_type(a)
            if typed is None:
                left.append((e["name"], a["name"], reason))
            else:
                attrs.append((a, typed))
        out.append(dict(e, rust_methods=methods, rust_attributes=attrs))
    return out, left


# ---- parameters as Rust types -------------------------------------------------------------------------------------

#: one scalar value type -> (Rust type, the Value made from `%(v)s`)
SCALARS = {"bool": ("bool", "Value::Bool(%(v)s)"), "int": ("i64", "Value::Int(%(v)s)"),
           "float": ("f64", "Value::Float(%(v)s)"), "str": ("&str", "Value::Text(%(v)s.to_owned())")}


def value_type(p):
    """(Rust argument type, Value expression of `%(v)s`) of a parameter, or None for a parameter whose only value is
    None (its default: no setter). One scalar type: that type; it or None: Option<it>; a tuple / list of numbers:
    &[f64]; any other form or union (array, dict, estimator, several scalar types): impl Into<Value>."""
    v = p["value"]
    if p.get("reading") in ("held_arrays", "named_arrays"):
        return None  # lane adapt2: the build's own argument (estimator_rs), never a setter
    if p.get("bytes"):
        # lane adapt2 (lm1 / lm2b BYTES): byte strings that may hold NUL bytes
        return ("&[&[u8]]", "Value::Bytes(%(v)s.iter().map(|b| b.to_vec()).collect())")
    if p["tuple_texts"]:
        # lane adapt2 (nn1b W4): a list of tuples, each its fields' texts
        return ("&[&[&str]]", "Value::tuple_texts(%(v)s)")
    if p.get("named_value"):
        # lane forms-a (plan "named_value": MultiLabelBinarizer's classes): kept as the value given (Value::integers
        # exact ints, Value::texts, Value::vector numbers), never forced to float64
        return ("impl Into<Value>", "%(v)s.into()")
    if v == "None":
        return None
    if v in SCALARS:
        return SCALARS[v]
    parts = v.split("|")
    if len(parts) == 2 and "None" in parts:
        other = parts[0] if parts[1] == "None" else parts[1]
        if other in SCALARS:
            ty, expr = SCALARS[other]
            return ("Option<%s>" % ty,
                    "match %%(v)s { Some(v) => %s, None => Value::None }" % (expr % {"v": "v"}))
    if v in ("tuple", "list"):
        return ("&[f64]", "Value::Numbers(%(v)s.to_vec())")
    return ("impl Into<Value>", "%(v)s.into()")


# ---- estimators.rs ---------------------------------------------------------------------------------------------

def output_doc(m):
    o = m["output"]
    if o["form"] == "self":
        return "the estimator, fitted in place"
    if o["form"] == "scalar":
        return "one number"
    if o["form"] == "result":
        return "its named outputs ([`Outputs`]: %s)" % (", ".join(
            "`%s`" % x["name"] for x in m.get("outputs", [])) or "the fields the core keeps")
    if o["role"] == "class_codes" or o["dtype"] == "labels":
        return "the class labels, in the form the fit took them ([`Labels`])"
    text = "`%s%s`" % (o["dtype"], o["shape"] or "")
    if o["role"] == "cluster_labels":
        text += " (cluster numbers from 0)"
    return text


def inputs_doc(m):
    return ", ".join("`%s`%s" % (i["name"], " (optional)" if i.get("optional") else "")
                     for i in m["inputs"]) or "no input"


def keywords_doc(m, indent):
    params = m.get("params") or []
    if not params:
        return []
    out = ["%s///" % indent, "%s/// Its keywords (through [`Options::keyword`]; the core checks them):" % indent]
    for q in params:
        out.append("%s/// - `%s` (%s, default `%s`): %s" % (indent, q["name"], q["value"], default_shown(q),
                                                         str(q["doc"]).replace("\n", " ")))
    return out


class Names:
    """The identifiers of one Rust scope: a second use of a name is refused in words."""

    def __init__(self, where, reserved=()):
        self.where = where
        self.used = set(reserved)

    def take(self, name, what, python=None):
        """`python`: the Python name `name` was made from by lower-casing it. NAMING RULE (the orchestrator's kpss_test
        rule, made one rule for every Rust scope by lane FIX-TEMPLATES): two Python names that differ only in letter
        case give one Rust name; the one with capitals takes the suffix `_upper` (d, d_upper). Any other collision is
        refused in words (the caller leaves the item out with a LEFT line where it can)."""
        if name in self.used and python is not None and python != python.lower():
            name += "_upper"
        if name in self.used:
            raise TemplateError("%s: %s gives the Rust name %s, which is taken (the naming rule refuses a collision)"
                                % (self.where, what, name))
        self.used.add(name)
        record(self.where, what, python, name)
        return name


# ---- the identifiers this template emits (lane adapter-names; tools/ops/check_adapter_names.py) ----------------------

#: while `identifiers` renders: (scope, kind, core, emitted) of every name a Names table gives and every struct named;
#: None otherwise (a plain render records nothing)
_RECORD = None
#: the file `identifiers` is rendering ("est" / "fn" / "const"): the scope's prefix, so a function's call builder and an
#: estimator of one name are kept apart (two Rust modules)
_SECTION = [""]
#: a Names `what`'s first word -> the check's kind of identifier (names.KINDS)
WHAT_KINDS = {"method": "method", "parameter": "method", "constructor": "method", "attribute": "attribute",
              "field": "field", "argument": "param", "module": "module", "constant": "constant",
              "function": "function", "type": "type"}


def record(scope, what, python, name):
    """Record one emitted name while `identifiers` renders (no-op otherwise)."""
    if _RECORD is None:
        return
    words = str(what).split()
    kind = WHAT_KINDS.get(words[0] if words else "", "local")
    if kind == "function" and "(its call builder)" in what:
        kind = "type"
    elif kind == "function" and "(its id)" in what:
        kind = "constant"
    core = python if python is not None else (words[1] if len(words) > 1 else name)
    scope = str(scope).replace(" (constructors)", "")
    _RECORD.append(("%s:%s" % (_SECTION[0], scope), kind, core, name))


def identifiers(plans):
    """Every identifier the Rust files give (check_adapter_names.py): (scope, kind, core name, emitted) of each name
    the Names tables take (methods, setters, accessors, fields, functions, call builders and their arguments, modules,
    constants) and each struct (estimator, builder, result object), from the same render, so nothing is missed. The
    scope is the Rust namespace: "est:<Struct>" (an impl), "est:<Struct>Builder", "est:crate" (the structs),
    "fn:functions.<module>", "fn:<CallBuilder>" (its arguments), "const:constants.<module>"."""
    global _RECORD
    plans = _plans_of(plans)
    rows = []
    _RECORD = rows
    try:
        for section, text in (("est", estimators_text), ("fn", functions_text), ("const", constants_text)):
            _SECTION[0] = section
            text(plans)
    finally:
        _RECORD = None
        _SECTION[0] = ""
    return rows


#: lane wire-gen: the estimator structs this file declares (estimators_text fills it before rendering), so an admit
#: method's state output is returned as its class's struct when there is one
OFFERED_TYPES = set()


def admit_rs(e, m, cell, names):
    """An admit method (C59; runtime Estimator::call_admit): the declared arrays as arguments ([`ArrayRef`]; an
    optional one an Option, a variadic list a slice, named arrays (name, array) pairs), every keyword through
    `options` (the core checks them, a required one refused when absent in Python's words); the result typed when the
    method has one output, else [`AdmitResult`]."""
    public = m["public"]
    where = "%s.%s" % (e["name"], m["name"])
    if m.get("protocol") in PROTOCOL:
        name = names.take(PROTOCOL[m["protocol"]], "method %s" % m["name"])
    else:
        name = names.take(rust_ident(public, where), "method %s" % public, public)
    args, build, keys = [], [], "None"
    fixed = []
    variadic = None
    order = []  # lane adapt2: the array block in the DECLARED order ((form, expr)), held arrays and several lists
    extra = []  # adapters4 (genfix4 G4-2): (param, arg) of an estimator param whose held arrays the block passes
    for a in m.get("arrays") or []:
        if a["held"] and not m.get("arrays_named"):
            # lane adapt2 (nn2b2 W1): the construction's held arrays (self.held), no argument
            order.append(("list", "self.held"))
            continue
        if a["held_by"] and not m.get("arrays_named"):
            # adapters4 (genfix4 G4-2, plan "held_by"): the estimator given as that param (any type that keeps arrays,
            # HeldArrays): its held arrays here, itself sent as the param's value
            parg = rust_ident(a["held_by"], where)
            if parg in fixed or parg == "options":
                parg += "_"
            fixed.append(parg)
            record("%s.%s" % (e["name"], name), "argument %s" % a["held_by"], a["held_by"], parg)
            args.append("%s: &dyn HeldArrays" % parg)
            order.append(("list", "%s.held_arrays()" % parg))
            extra.append((a["held_by"], parg))
            continue
        arg = rust_ident(a["name"], where)
        if arg in fixed or arg == "options":
            arg += "_"
        fixed.append(arg)
        record("%s.%s" % (e["name"], name), "argument %s" % a["name"], a["name"], arg)
        if m.get("arrays_named"):
            args.append("%s: &[(&str, ArrayRef<'_>)]" % arg)
            variadic = ("named", arg)
            continue
        if a.get("variadic"):
            args.append("%s: &[ArrayRef<'_>]" % arg)
            variadic = ("list", arg)
            order.append(("list", arg))
            continue
        if a.get("optional"):
            args.append("%s: Option<ArrayRef<'_>>" % arg)
            build.append(arg)
            order.append(("one", arg))
        else:
            args.append("%s: ArrayRef<'_>" % arg)
            build.append("Some(%s)" % arg)
            order.append(("one", "Some(%s)" % arg))
    lines = ["    /// `%s` of the Python class: a typed core admission (its values checked by the core, in Python's" % public,
             "    /// order and words; every keyword through [`Options::keyword`], a list of tensors as",
             "    /// [`Value::Tensors`])."]
    if variadic and variadic[0] == "named":
        body = ["        let keys_: Vec<&str> = %s.iter().map(|(k, _)| *k).collect();" % variadic[1],
                "        let arrays_: Vec<Option<ArrayRef<'_>>> = %s.iter().map(|(_, a)| Some(*a)).collect();" % variadic[1]]
        keys = "Some(&keys_)"
    elif len([f for f, _ in order if f == "list"]) > 1 or any(x == "self.held" for _, x in order) or extra:
        # (lane adapt2: the held arrays and the caller's lists, in the declared order)
        body = ["        let mut arrays_: Vec<Option<ArrayRef<'_>>> = Vec::new();"]
        for form, expr in order:
            if form == "list":
                body.append("        arrays_.extend(%s.iter().map(|a| Some(*a)));" % expr)
            else:
                body.append("        arrays_.push(%s);" % expr)
    elif variadic:
        body = ["        let mut arrays_: Vec<Option<ArrayRef<'_>>> = vec![%s];" % ", ".join(build),
                "        arrays_.extend(%s.iter().map(|a| Some(*a)));" % variadic[1]]
    else:
        body = ["        let arrays_: [Option<ArrayRef<'_>>; %d] = [%s];" % (len(build), ", ".join(build))]
    outs = m.get("outputs") or []
    kinds = [o.get("kind") for o in outs]
    if extra:
        # (adapters4: the held_by estimators as their params' values, packed with the caller's options)
        call = "self.inner.call_admit_with(%s.get()?, &arrays_, %s, &[%s], Some(options), &[%s])" % (
            cell, keys, ", ".join(rust_str(k) for k in kinds),
            ", ".join("(%s, %s.held_value())" % (c_lit(p), arg) for p, arg in extra))
    else:
        call = "self.inner.call_admit(%s.get()?, &arrays_, %s, &[%s], Some(options))" % (
            cell, keys, ", ".join(rust_str(k) for k in kinds))
    sig = ", ".join(["&self"] + args + ["options: &Options<'_>"])
    if not outs or set(kinds) <= {"none", "self"}:
        lines += ["    pub fn %s(%s) -> Result<()> {" % (name, sig)] + body + ["        %s?;" % call, "        Ok(())"]
    elif len(outs) == 1 and kinds[0] in ("tensor", "int"):
        lines += ["    pub fn %s(%s) -> Result<i64> {" % (name, sig)] + body + ["        %s?.word(0)" % call]
    elif len(outs) == 1 and kinds[0] == "scalar":
        lines += ["    pub fn %s(%s) -> Result<f64> {" % (name, sig)] + body + ["        Ok(%s?.value)" % call]
    elif len(outs) == 1 and kinds[0] == "state":
        cls = outs[0].get("kind_name") or ""
        if cls in OFFERED_TYPES:
            lines += ["    pub fn %s(%s) -> Result<%s> {" % (name, sig, cls)] + body + [
                "        Ok(%s { inner: %s?.take_state(0)? })" % (cls, call)]
        else:
            lines += ["    pub fn %s(%s) -> Result<Estimator> {" % (name, sig)] + body + [
                "        %s?.take_state(0)" % call]
    elif len(outs) == 1 and kinds[0] == "data" and output_container(outs[0]) is not None:
        # lane forms-a (plan.container_of): the one data output in its container (Session.shape's tuple of ints)
        ty, tail = output_container(outs[0])
        lines += ["    pub fn %s(%s) -> Result<%s> {" % (name, sig, ty)] + body + [
            "        let outputs_ = %s?.outputs;" % call, "        %s" % tail]
    elif kinds and set(kinds) <= {"tensors", "data"}:
        lines += ["    pub fn %s(%s) -> Result<Outputs> {" % (name, sig)] + body + ["        Ok(%s?.outputs)" % call]
    else:
        lines += ["    pub fn %s(%s) -> Result<AdmitResult> {" % (name, sig)] + body + ["        %s" % call]
    lines += ["    }", ""]
    if m["hidden"]:
        # lane adapt2 (nn2b2 W2, plan "hidden"): the adapter's own call (bind_params runs at build): private
        lines = ["    #[allow(dead_code)]"] + [x.replace("    pub fn ", "    fn ", 1) for x in lines]
    return lines


def method_forms_doc(m):
    """lane forms-a round 2 (lane wiring-core's method keys, read from the method plan): the doc lines of what the
    caller hands over; the runtime adds nothing."""
    out = []
    if m.get("x_table"):
        # lane forms-c (plan.TABLE_FORM, method key x_table): the X of rows may be THE TABLE X (runtime.rs Table: a
        # `View::from(&table)`, MOJOLEARN_X_TABLE), its columns lent for the call
        out.append("    /// X may be a `Table` (numbers, texts and categorical columns, MOJOLEARN_X_TABLE): give it as "
                   "`&table`; its columns are lent for the call.")
    if m.get("x_rank4"):
        # MOJOLEARN_INPUT_X4 (capi/mojolearn_core.h): a rank-4 X passed as n x (c*h*w), C order, no steps word
        out.append("    /// X may be rank 4 (n x c x h x w, a CNN's images): give it as [`View::images`] (n rows of c*h*w "
                   "values in C order, MOJOLEARN_INPUT_X4).")
    if m.get("fit_keywords_of"):
        out.append("    /// [`Options::keyword`] passes a fit keyword of the estimator given as `%s` (Python's "
                   "**fit_params): the core forwards it and refuses an unknown name in that estimator's words."
                   % m["fit_keywords_of"])
    # (lane runtime-decisions: the "exog_rows" doc line is gone with the key: the core takes exog in any rank)
    return out


def method_rs(e, m, kind, detail, cell, names):
    # lane forms-a round 2: the method keys' doc lines, before the method's own (none before nothing)
    lines = method_rs_lines(e, m, kind, detail, cell, names)
    # lane adapter-names: a method the name rule renames (a keyword: match -> match_) gives its core name in the doc
    # of each of its forms (`match_`, `match__with`, `match__into`, ...); a protocol method keeps Rust's idiom
    public = str(m["public"])
    if lines and m.get("protocol") not in PROTOCOL:
        note = renamed_doc(public, rust_ident(public, "%s.%s" % (e["name"], public)), "    ")
        if note:
            lines = [x for line in lines for x in (note + [line] if line.startswith("    pub fn ") else [line])]
    return (method_forms_doc(m) + lines) if lines else lines


def rust_split_offered(m, kind, detail, x_opt):
    """Lane adapter-split-key: True when a rows method's per-output form `<method>_outputs(x)` is written (plan
    split_by_attribute on a rows method of a required X answering numbers of a fixed element type); the conformance's
    split cases call only such a method."""
    return bool(m.get("split_by_attribute") and kind == "rows" and detail != "labels" and not x_opt
                and any(i["name"] == "X" for i in m.get("inputs") or []) and not m.get("output_dtype_from_block"))


def method_rs_lines(e, m, kind, detail, cell, names):
    if kind == "admit":
        return admit_rs(e, m, cell, names)
    ins = {i["name"]: i for i in m["inputs"]}
    has_x = "X" in ins
    x_opt = has_x and ins["X"].get("optional")
    has_y = "y" in ins
    y_opt = has_y and ins["y"].get("optional")
    takes_w = "sample_weight" in ins
    # partial_fit's `classes` and a scalar argument travel as keywords by name (header ABI 10: "its `classes` (labels)
    # travels as the partial_fit keyword `classes`"; "scalars travel as keywords, never as a fake X"); W2-GEN T-CR
    # (ABI 11): exog and lengths too (offer.KEYWORD_INPUTS: Value::Array / Value::Integers / Value::Texts by name), and
    # the keywords Python takes by position (Rust has no default arguments: by name in `Options`)
    by_name = [n for n in ins if n in plan.KEYWORD_INPUTS or ins[n].get("scalar")]
    by_name += [k for k in m["python_positional"] if k not in by_name]
    keywords = bool(m.get("params")) or bool(by_name)
    where = "%s.%s" % (e["name"], m["name"])
    protocol = m.get("protocol")
    public = m["public"]
    if protocol in PROTOCOL:
        name = names.take(PROTOCOL[protocol], "method %s (protocol %s)" % (m["name"], protocol))
    else:
        # W2-GEN T-CR: its public name (offer.public_name: MCMC's fit is Python's `run`)
        name = names.take(rust_ident(public, where), "method %s" % public, public)
    if kind == "names":
        # ABI 11: get_feature_names_out (op MOJOLEARN_OP_NAMES: the core answers it; input_features texts or None)
        return ["    /// `%s(input_features)` of the Python class: the output feature names (the core answers them)." % public,
                "    pub fn %s(&self, input_features: Option<&[&str]>) -> Result<Vec<String>> {" % name,
                "        self.inner.get_feature_names_out(input_features)",
                "    }",
                ""]
    if m.get("result_object") and kind not in ("fit", "partial"):
        raise TemplateError("%s returns a result object from a %s call, which the Rust form gives for a fit only"
                            % (where, kind))
    # the arguments in the manifest's `positional` order (Python's: X, y, then the rest). Rust takes X and y as
    # arguments; a y the schema does not list is Python's ignored y=None (nothing to pass, no argument); every other
    # input (sample_weight, classes, a scalar) travels by name in `Options`
    positional = m["stated_positional"]
    if positional is None:
        raise TemplateError("%s: the manifest method has no `positional` order (rerun python3 "
                            "tools/ops/gen_member_schema.py)" % where)
    if (has_x and "X" not in positional) or (has_y and "y" not in positional):
        raise TemplateError("%s: positional %r does not name every argument the Rust method takes (%s)"
                            % (where, positional, ", ".join(n for n in ("X", "y") if n in ins)))
    args = []
    x_expr = "View::none()"  # a method without X: x NULL (header "A method without X ... takes x NULL")
    y_expr = "None"
    for arg in positional:
        if arg == "X" and has_x:
            if x_opt:
                args.append("x: Option<View<'a>>")
                x_expr = "x.unwrap_or_else(View::none)"
            else:
                args.append("x: impl Into<View<'a>>")
                x_expr = "x.into()"
        elif arg == "y" and has_y:
            args.append("y: Option<Target<'a>>" if y_opt else "y: impl Into<Target<'a>>")
            y_expr = "y" if y_opt else "Some(y.into())"
    x_doc = ""
    if has_x and ins["X"]["shape"] and ins["X"]["shape"].count(",") == 2:
        x_doc = " X of rank 3 is a [`View::sequences`] (rows x steps x features)."
    head = "    /// `%s` of the Python class: %s -> %s.%s" % (public, inputs_doc(m), output_doc(m), x_doc)
    if by_name:
        head += " %s by name in [`Options`]." % ", ".join("`%s`" % n for n in by_name)
    if m.get("nested_result") == "__":
        head += " Python's `result[a][b]` is [`Outputs::nested`]`(a, b)`."
    out = []
    # lane adapter-split-key (plan.py SPLIT rule, one for every adapter; Rust's return type is one Matrix): a split
    # method keeps its one-array forms, which refuse a fit of several outputs naming the per-output method
    # (`Estimator::split_refuse` after the call: one sizing read), and gains `<method>_outputs`, one view per output
    sb = plan.split_by_attribute(m)
    split = refuse = None
    if sb:
        if not rust_split_offered(m, kind, detail, x_opt):
            raise TemplateError("%s is cut per output (split_by_attribute) but has no Rust per-output form" % where)
        split = names.take(name + "_outputs", "method %s" % m["name"])
        refuse = "        self.inner.split_refuse(%s, %s)" % (c_lit(sb), rust_str(plan.split_refusal(e["name"], public,
                                                                                                   split)))
    if protocol == "len":
        # __len__: one number, the Python int (exact: a count the core answers as a float64 word)
        is_empty = names.take("is_empty", "method %s (protocol len)" % m["name"])
        return [head,
                "    pub fn %s(&self) -> Result<usize> {" % name,
                "        let n = self.inner.call_scalar(%s.get()?, View::none(), None, None)?;" % cell,
                "        if n >= 0.0 && n.fract() == 0.0 && n <= usize::MAX as f64 {",
                "            Ok(n as usize)",
                "        } else {",
                "            Err(Error::adapter(\"RuntimeError\", format!(\"mojolearn core answered a length of {n}\")))",
                "        }",
                "    }",
                "",
                "    /// True when [`Self::%s`] is 0." % name,
                "    pub fn %s(&self) -> Result<bool> {" % is_empty,
                "        Ok(self.%s()? == 0)" % name,
                "    }",
                ""]
    if protocol == "getitem":
        # __getitem__(ind): its one required keyword as the argument
        return [head,
                "    pub fn %s(&self, ind: i64) -> Result<Outputs> {" % name,
                "        let options = Options::new().keyword(\"ind\", ind);",
                "        self.inner.call_result(%s.get()?, View::none(), None, Some(&options))" % cell,
                "    }",
                ""]
    variants = [(name, None)]
    if takes_w or keywords:
        variants.append((names.take(name + "_with", "method %s" % m["name"]), "options"))
    for ident, opts in variants:
        sig = list(args) + (["options: &Options<'a>"] if opts else [])
        opt_expr = "Some(options)" if opts else "None"
        life = "<'a>" if any("'a" in s for s in sig) else ""
        lines = [head]
        if opts:
            lines.append("    ///")
            lines.append("    /// With [`Options`]: %s." % ", ".join(
                (["the sample weights"] if takes_w else []) + (["the method's keywords"] if m.get("params") else [])
                + ["`%s` by name" % n for n in by_name]))
            lines += keywords_doc(m, "    ")
        recv, call_args = "&self", "%s.get()?, %s, %s, %s" % (cell, x_expr, y_expr, opt_expr)
        if kind in ("fit", "partial") and m.get("result_object"):
            # W2-GEN T-CR: the method returns Python's result object (STL fit's DecomposeResult): the fit, then the
            # struct of its attribute reads (result_struct)
            struct, reads = result_struct_reads(e, m)
            lines.append("    pub fn %s%s(&mut self, %s) -> Result<%s> {" % (ident, life, ", ".join(sig), struct))
            lines.append("        self.inner.fit_spec(%s)?;" % call_args)
            lines.append("        Ok(%s { %s })" % (struct, ", ".join("%s: self.inner.attr_stored(%s)?" % (f, c_lit(a))
                                                               for f, a in reads)))
        elif kind in ("fit", "partial"):
            lines.append("    pub fn %s%s(&mut self, %s) -> Result<()> {" % (ident, life, ", ".join(sig)))
            lines.append("        self.inner.fit_spec(%s)" % call_args)
        elif kind == "fit_result":
            lines.append("    pub fn %s%s(&mut self, %s) -> Result<Outputs> {" % (ident, life, ", ".join(sig)))
            lines.append("        self.inner.fit_result(%s)" % call_args)
        elif kind == "fit_rows":
            if detail == "labels":
                lines.append("    pub fn %s%s(&mut self, %s) -> Result<Labels> {" % (ident, life, ", ".join(sig)))
                lines.append("        self.inner.fit_labels(%s)" % call_args)
            else:
                lines.append("    pub fn %s%s(&mut self, %s) -> Result<Matrix<%s>> {" % (ident, life, ", ".join(sig),
                                                                                       detail))
                lines.append("        self.inner.fit_rows(%s)" % call_args)
        elif kind == "rows":
            ret = "Labels" if detail == "labels" else "Matrix<%s>" % detail
            fn = "call_labels" if detail == "labels" else "call_rows"
            if detail != "labels" and m["output_dtype_from_block"]:
                # adapters4 (genfix4 G4-4): the model's own dtype (the core's OUTPUTS answer), never a fixed float32
                ret, fn = "NdArray", "call_rows_any"
            if sb:
                lines.append("    ///")
                lines.append("    /// %s" % plan.split_doc(sb, split, "whole"))
            lines.append("    pub fn %s%s(%s, %s) -> Result<%s> {" % (ident, life, recv, ", ".join(sig), ret))
            if sb:
                lines.append("        let answer: %s = self.inner.%s(%s.get()?, %s, %s)?;" % (ret, fn, cell, x_expr,
                                                                                         opt_expr))
                lines.append(refuse + "?;")
                lines.append("        Ok(answer)")
            else:
                lines.append("        self.inner.%s(%s.get()?, %s, %s)" % (fn, cell, x_expr, opt_expr))
        elif kind == "rows_y":
            lines.append("    pub fn %s%s(%s, %s) -> Result<Matrix<%s>> {" % (ident, life, recv, ", ".join(sig), detail))
            lines.append("        self.inner.call_rows_y(%s)" % call_args)
        elif kind == "result":
            lines.append("    pub fn %s%s(%s, %s) -> Result<Outputs> {" % (ident, life, recv, ", ".join(sig)))
            lines.append("        self.inner.call_result(%s)" % call_args)
        else:  # scalar
            lines.append("    pub fn %s%s(%s, %s) -> Result<f64> {" % (ident, life, recv, ", ".join(sig)))
            lines.append("        self.inner.call_scalar(%s)" % call_args)
        lines = [s.replace("(&self, ) ", "(&self) ").replace("(&mut self, ) ", "(&mut self) ") for s in lines]
        lines.append("    }")
        out += lines + [""]
    if kind == "rows" and detail != "labels" and not x_opt:
        into = names.take(name + "_into", "method %s" % m["name"])
        out += [head,
                "    ///",
                "    /// Written into `dst` (rows of X x the output's columns), in its element type and layout: no",
                "    /// allocation."]
        if sb:
            out += ["    /// %s" % plan.split_doc(sb, split, "whole"),
                    "    pub fn %s<'a, T: Element>(&self, x: impl Into<View<'a>>, dst: MatrixViewMut<'_, T>) -> Result<()> {"
                    % into,
                    "        self.inner.call_into(%s.get()?, x.into(), dst, None)?;" % cell,
                    refuse,
                    "    }", ""]
        else:
            out += ["    pub fn %s<'a, T: Element>(&self, x: impl Into<View<'a>>, dst: MatrixViewMut<'_, T>) -> Result<()> {"
                    % into,
                    "        self.inner.call_into(%s.get()?, x.into(), dst, None)" % cell,
                    "    }", ""]
    if sb:
        # the per-output form (plan.py SPLIT rule): PerOutput, one column-major buffer the core writes (a documented
        # dst layout) and one view per output: no adapter copy
        out += [head,
                "    ///",
                "    /// %s" % plan.split_doc(sb, None, "parts"),
                "    /// Each part is a (rows, k_j) column-major view into the one buffer the result owns.",
                "    pub fn %s<'a>(&self, x: impl Into<View<'a>>) -> Result<PerOutput<%s>> {" % (split, detail),
                "        self.inner.call_split(%s.get()?, x.into(), None, %s)" % (cell, c_lit(sb)),
                "    }", ""]
    if (m.get("sparse") or {}).get("output") in ("same", "csr") and kind in ("rows", "result"):
        # lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a sparse X answered in CSR form (its structure
        # X's when the core keeps it): Estimator::call_sparse reads the RESULT's parts
        sname = names.take(name + "_sparse", "method %s" % m["name"])
        out += [head,
                "    ///",
                "    /// For a sparse X: the answer in CSR form (`indptr` / `indices` `None`: X's own structure).",
                "    pub fn %s(&self, x: &SparseMatrix<'_>, options: Option<&Options<'_>>) -> Result<SparseOutput> {"
                % sname,
                "        self.inner.call_sparse(%s.get()?, x, options)" % cell,
                "    }", ""]
    return out




def result_struct_reads(e, m):
    """(the Rust struct name, [(field, attribute)]) of a method's "result_object" ({"class", "attributes"}: Python's
    DecomposeResult), the struct named `<Estimator><Class>` at the crate root (W2-GEN T-CR). TemplateError when the
    manifest's object is not one Rust can name."""
    obj = m.get("result_object") or {}
    where = "%s.%s result_object" % (e["name"], m["name"])
    struct = type_ident(str(e["name"]) + str(obj.get("class")), where)
    attrs = obj.get("attributes")
    if not isinstance(attrs, list) or not attrs:
        raise TemplateError("%s: names no attributes" % where)
    fields = Names(struct)
    return struct, [(fields.take(rust_ident(a, where), "field %s" % a, a), a) for a in attrs]


def compose_struct_fields(e, a):
    """(the Rust struct name, [(field, attribute)], [(field, param)]) of an attribute's "compose" ({"class", "fields",
    "params"}: Python's monitor_ object), the struct named `<Estimator><Class>` at the crate root (W2-GEN T-CR)."""
    comp = a["compose"] or {"class": None, "fields": [], "params": []}
    where = "%s.%s compose" % (e["name"], a["name"])
    struct = type_ident(str(e["name"]) + str(comp["class"]), where)
    names = Names(struct)
    fields = [(names.take(rust_ident(k, where), "field %s" % k, k), v) for k, v in comp["fields"]]
    params = [(names.take(rust_ident(k, where), "field %s" % k, k), v) for k, v in comp["params"]]
    return struct, fields, params


def object_structs(e):
    """The crate-root structs of an estimator's result objects and composed attributes (each once), with LEFT lines for
    the ones Rust cannot name (their method or attribute is then LEFT too, by its own TemplateError)."""
    out, seen = [], set()
    for m, kind, _ in e.get("rust_methods", []):
        if not m.get("result_object") or kind not in ("fit", "partial"):
            continue
        try:
            struct, reads = result_struct_reads(e, m)
        except TemplateError as why:
            out += ["// LEFT: %s.%s: its result object: %s" % (e["name"], m["name"], " ".join(str(why).split())), ""]
            continue
        if struct in seen:
            continue
        seen.add(struct)
        record("crate", "type %s" % struct, "%s.%s" % (e["name"], m["name"]), struct)
        out += doc("Python's `%s` of `%s.%s`: the fitted attributes the call returns, each read once after it, as "
                   "stored (None: a None attribute)." % (m["result_object"].get("class"), e["name"], m["public"]))
        out += ["#[derive(Clone, Debug, PartialEq)]", "pub struct %s {" % struct]
        for f, attr in reads:
            out += ["    /// `%s`." % attr, "    pub %s: Option<FunctionOutput>," % f]
        out += ["}", ""]
    for a, typed in e.get("rust_attributes", []):
        if typed[1] != "compose":
            continue
        try:
            struct, fields, params = compose_struct_fields(e, a)
        except TemplateError as why:
            out += ["// LEFT: %s.%s: its composed object: %s" % (e["name"], a["name"], " ".join(str(why).split())), ""]
            continue
        if struct in seen:
            continue
        seen.add(struct)
        record("crate", "type %s" % struct, "%s.%s" % (e["name"], a["name"]), struct)
        out += doc("Python's `%s` (`%s.%s`): its fitted fields read as stored, its settings as the parameter values."
                   % (a["compose"].get("class"), e["name"], a["name"]))
        out += ["#[derive(Clone, Debug, PartialEq)]", "pub struct %s {" % struct]
        for f, attr in fields:
            out += ["    /// The fitted `%s`." % attr, "    pub %s: Option<FunctionOutput>," % f]
        for f, param in params:
            out += ["    /// The parameter `%s`." % param, "    pub %s: ParamValue," % f]
        out += ["}", ""]
    return out


def attribute_rs(e, a, typed, names):
    ret, call = typed
    ident = names.take(rust_ident(a["name"], "%s.%s" % (e["name"], a["name"])), "attribute %s" % a["name"], a["name"])
    served = a.get("as") or a.get("dtype")
    text = doc("%s (`%s`, %s)." % (str(a.get("doc", "")).rstrip("."), a.get("shape"), served), "    ")
    text += renamed_doc(a["name"], ident, "    ")  # lane adapter-names: a renamed accessor gives its core name
    if call == "class_value":
        return text + ["    ///", "    /// The class's constant (no core read).",
                       "    pub fn %s(&self) -> &'static str {" % ident, "        %s" % rust_str(str(a["class_value"])),
                       "    }", ""]
    if call == "param":
        return text + ["    ///", "    /// The construction value (the record: `get_param`), no fitted read.",
                       "    pub fn %s(&self) -> Result<ParamValue> {" % ident,
                       "        self.inner.get_param(%s)" % rust_str(a["name"]), "    }", ""]
    if call == "dict":
        return text + ["    ///", "    /// Python's dict over the manifest's keys of the float64 values read (none: empty).",
                       "    pub fn %s(&self) -> Result<Vec<(String, f64)>> {" % ident,
                       "        self.inner.attribute_dict(%s, &[%s])" % (
                           c_lit(a["name"]), ", ".join(rust_str(k) for k in a["dict_keys"])), "    }", ""]
    if call == "sentinel":
        # ABI 14 (lane adapters2; core-labels-out row 9): the core's OPTIONAL items, no sentinel compared here
        return text + ["    ///", "    /// An entry Python holds as None is None; an attribute that is None is None.",
                       "    pub fn %s(&self) -> Result<Option<Vec<Option<i64>>>> {" % ident,
                       "        self.inner.attribute_optional(%s)" % c_lit(a["name"]),
                       "    }", ""]
    if call == "none":
        # ABI 11 (W2-GEN T-CR): always Python's None, no core read
        return text + ["    ///", "    /// Always Python's None.",
                       "    pub fn %s(&self) -> Value {" % ident, "        Value::None", "    }", ""]
    if call == "self":
        return text + ["    ///", "    /// The estimator itself (Python's attribute is the object).",
                       "    pub fn %s(&self) -> &Self {" % ident, "        self", "    }", ""]
    if call == "text":
        what = "a JSON document's text" if a.get("text") == "json" else "UTF-8 text"
        return text + ["    ///", "    /// %s (the core's bytes, decoded once)." % what[0].upper() + what[1:],
                       "    pub fn %s(&self) -> Result<String> {" % ident,
                       "        let bytes = self.inner.attribute_bytes(%s)?;" % c_lit(a["name"]),
                       "        String::from_utf8(bytes).map_err(|_| Error::adapter(\"UnicodeDecodeError\", "
                       "\"mojolearn core answered text that is not UTF-8\"))",
                       "    }", ""]
    if call == "container":
        # lane forms-a (plan.container_of): Python's tuple / list / dict / CSR record as Rust holds it
        cf = a["container_form"]
        what = {"csr": "Python's CSR record (indptr, indices, data, shape)",
                "dict": "Python's dict keyed by `%s`, as (key, value) pairs in order" % cf["keys_from"]}.get(
                    cf["container"], "Python's %s%s" % (cf["container"], ", one per row" if cf["rows"] else ""))
        return text + ["    ///", "    /// %s." % what, "    pub fn %s(&self) -> Result<%s> {" % (ident, ret)] + \
            container_body(a) + ["    }", ""]
    if call == "compose":
        struct, fields, params = compose_struct_fields(e, a)
        reads = ["%s: self.inner.attr_stored(%s)?" % (f, c_lit(src)) for f, src in fields]
        reads += ["%s: self.inner.get_param(%s)?" % (f, rust_str(src)) for f, src in params]
        return text + ["    pub fn %s(&self) -> Result<%s> {" % (ident, struct),
                       "        Ok(%s { %s })" % (struct, ", ".join(reads)),
                       "    }", ""]
    return (text
            + ["    pub fn %s(&self) -> Result<%s> {" % (ident, ret),
               "        self.inner.%s(%s)" % (call, c_lit(a["name"])),
               "    }", ""])


def estimator_rs(e):
    name = e["name"]
    builder = name + "Builder"
    prefix = "M_%s__" % name.upper()
    out = []
    out += doc(str(e["doc"]))
    if e.get("python_def"):
        out += ["///", "/// Python makes it with `%s(...)`; here its builder." % e["python_def"]]
    out += ["///",
            "/// Made by [`%s::builder`] with the Python class's parameters: only the ones set are sent; the core" % name,
            "/// applies every default, check and refusal text. Fitted in place; dropping it frees its core state.",
            "#[derive(Debug)]",
            "pub struct %s {" % name,
            "    inner: Estimator,",
            "}",
            ""]
    # the builder
    setters = Names("%sBuilder" % name, BUILDER_RESERVED)
    none_only = [p["name"] for p in e["params"] if value_type(p) is None]
    out += ["/// The builder of [`%s`]: one setter per parameter of the Python class `%s`." % (name, name)]
    if none_only:
        out += ["///", "/// Parameters whose only value is their default (None) have no setter: %s." % ", ".join(
            "`%s`" % n for n in none_only)]
    out += ["#[derive(Clone, Debug, Default)]", "#[must_use]", "pub struct %s {" % builder, "    params: Params,", "}", "",
            "impl %s {" % builder]
    for p in e["params"]:
        typed = value_type(p)
        if typed is None:
            continue
        ty, expr = typed
        try:
            stem = rust_ident(p["name"], "%s(%s)" % (name, p["name"]))
            while stem in BUILDER_RESERVED:
                stem += "_"  # the argument rule (function_rs; lane adapter-fix): `set_`, `build_`, as a keyword's
            ident = setters.take(stem, "parameter %s" % p["name"], p["name"])
        except TemplateError as why:
            # lane FIX-TEMPLATES: no setter of its own (the builder's `set(name, value)` still takes it by name)
            out += ["    // LEFT: %s(%s): its setter: %s" % (name, p["name"], " ".join(str(why).split()))]
            continue
        text = "%s Python default: `%s`%s." % (str(p["doc"]).rstrip(".") + ".", default_shown(p),
                                               "; required" if p.get("required") else "")
        if p["name"] == "device":
            text += " Kernels exist for: %s; the linked library runs one column (`column()`)." % ", ".join(e["devices"])
        if p["name"] == "numeric_mode":
            text += " Kernels exist for: %s; the linked library runs one mode (`column()`)." % ", ".join(e["modes"])
        out += doc(text, "    ")
        out += renamed_doc(p["name"], ident, "    ")  # lane adapter-names: a renamed setter gives its core name
        # (lane adapt2, wire-gen2 A10.4: a "lent" param's ARRAY is lent at any size: put_lent_static)
        out += ["    pub fn %s(mut self, value: %s) -> Self {" % (ident, ty),
                "        self.params.%s(%s, %s);" % ("put_lent_static" if p.get("lent") else "put_static",
                                                  c_lit(p["name"]), expr % {"v": "value"}),
                "        self",
                "    }",
                ""]
    out += ["    /// Any parameter by its Python name, as any [`Value`] (the core refuses an unknown name in Python's",
            "    /// words%s)." % ("; its **kwargs alias names pass through to the core" if e.get("kwargs") else ""),
            "    pub fn set(mut self, name: &str, value: impl Into<Value>) -> Self {",
            "        self.params.set(name, value);",
            "        self",
            "    }",
            ""]
    # W2-GEN T-CR: "construct_input": "data" (WaveletPacket(data, ...)): the builder's build takes the data and fits
    data_fit = None
    construct_with = None
    held = [({"name": h["param"]}, {"name": h["method"]}) for h in e["held"]]
    for p, dm in [({"name": d["param"]}, {"name": d["method"]}) for d in e["dict_delivered"]]:
        # lane adapt2 (lm2b GEN 3): the value's dict form (named arrays), None at the construction, then handed to the
        # delivering method's named array block once
        arg = rust_ident(p["name"], name)
        out += ["    /// Makes the estimator with `%s` given as NAMED ARRAYS (Python's dict form): None at the construction," % (
                    p["name"]),
                "    /// then handed to `%s`; the core checks both, in Python's words." % dm["name"],
                "    pub fn build_named(mut self, %s: &[(&str, ArrayRef<'_>)]) -> Result<%s> {" % (arg, name),
                "        self.params.put_static(%s, Value::None);" % c_lit(p["name"]),
                "        let inner = Estimator::make_static(%s, self.params)?;" % c_lit(name),
                "        let keys_: Vec<&str> = %s.iter().map(|(k, _)| *k).collect();" % arg,
                "        let arrays_: Vec<Option<ArrayRef<'_>>> = %s.iter().map(|(_, a)| Some(*a)).collect();" % arg,
                "        inner.call_admit(%s%s.get()?, &arrays_, Some(&keys_), &[], None)?;" % (
                    prefix, rust_ident(dm["name"], name).upper()),
                "        Ok(%s { inner })" % name,
                "    }",
                ""]
    if held:
        # lane adapt2 (nn2b2 W1, offer.held_arrays): the arrays the estimator keeps, borrowed MUTABLY for its life
        # ('p: ArrayRef::inout), bound once through the hidden delivering method and passed as every held array
        hp, hm = held[0]
        arg = rust_ident(hp["name"], name)
        out += ["    /// Makes the estimator over `%s` (the caller's arrays, borrowed for the estimator's life: the core" % (
                    hp["name"]),
                "    /// writes them in place at every step; make each with [`ArrayRef::inout`]), handed once to `%s`;" % (
                    hm["name"]),
                "    /// the core checks every value, in Python's words.",
                "    pub fn build<'p>(self, %s: &[ArrayRef<'p>]) -> Result<%s<'p>> {" % (arg, name),
                # ABI 14 (lane adapters2; core-state row 28): the kept arrays are the construction's array block, in
                # ONE call (Estimator::make_block_static); no bind call after it
                "        let block_: Vec<(&str, ArrayRef<'_>)> = %s.iter().map(|a| (\"\", *a)).collect();" % arg,
                "        let inner = Estimator::make_block_static(%s, self.params, &block_, None)?;" % c_lit(name),
                "        Ok(%s { inner, held: %s.to_vec() })" % (name, arg),
                "    }",
                "}",
                ""]
    elif e.get("construct_with"):
        # nn3 (construct_with): made by name, then the named method takes the named_arrays param as its array block
        construct_with = next((m for m, k, _ in e["rust_methods"] if m["name"] == e["construct_with"]), None)
        if construct_with is None:
            raise TemplateError("%s is made with %s(...) (construct_with), which Rust does not offer" % (
                name, e["construct_with"]))
        na = next((p["name"] for p in e["params"] if p.get("reading") == "named_arrays"), "arrays")
        out += ["    /// Makes the estimator, then hands it `%s` (Python's dict of arrays by name) through" % na,
                "    /// `%s`; the core checks both, in Python's words (a refusal of the second frees the state)." % (
                    e["construct_with"]),
                "    pub fn build(self, %s: &[(&str, ArrayRef<'_>)]) -> Result<%s> {" % (rust_ident(na, name), name),
                # ABI 14 (lane adapters2; core-state row 28): the named arrays are the construction's block, ONE call
                "        let inner = Estimator::make_block_static(%s, self.params, %s, None)?;" % (
                    c_lit(name), rust_ident(na, name)),
                "        Ok(%s { inner })" % name,
                "    }",
                "}",
                ""]
    elif e.get("construct_input"):
        data_fit = next((m for m, k, _ in e["rust_methods"] if m["name"] == "fit" and k == "fit"), None)
        if data_fit is None:
            raise TemplateError("%s takes its data at construction (construct_input data), and Rust offers no fit form "
                                "to run it" % name)
        # ABI 14 (lane adapters2; core-state row 28): the state and its constructing fit in ONE call
        # (Estimator::make_block_static: the data as the fit's array block, or as x)
        if data_fit.get("arrays"):
            # lane wire-gen (p1c W-7): the constructing fit takes the data as its array block (BatchFeed's batches)
            arg, ty = rust_ident(e["construct_input"], name), "ArrayRef<'_>"
            make = "        let inner = Estimator::make_block_static(%s, self.params, &[(%s, %s)], None)?;" % (
                c_lit(name), rust_str(data_fit["arrays"][0]["name"]), arg)
            sig = "    pub fn build(self, %s: %s) -> Result<%s> {" % (arg, ty, name)
        else:
            make = "        let inner = Estimator::make_block_static(%s, self.params, &[], Some(data.into()))?;" % (
                c_lit(name))
            sig = "    pub fn build<'a>(self, data: impl Into<View<'a>>) -> Result<%s> {" % name
        out += ["    /// Makes the estimator and fits it on its data (Python's `%s(%s, ...)`: the constructor takes the" % (
                    name, e["construct_input"]),
                "    /// data and fits); the constructor checks run first, in Python's words. The values given are lent to",
                "    /// the core (no copy) and kept by the estimator.",
                sig,
                make,
                "        Ok(%s { inner })" % name,
                "    }",
                "}",
                ""]
    else:
        out += ["    /// Makes the estimator: the core's constructor checks run now, in Python's words; every other check runs",
                "    /// at fit, as in Python. ARRAY / INTEGERS values are lent to the core (no copy) and kept by the",
                "    /// estimator.",
                "    pub fn build(self) -> Result<%s> {" % name,
                "        Ok(%s { inner: Estimator::make_static(%s, self.params)? })" % (name, c_lit(name)),
                "    }",
                "}",
                ""]
    out += object_structs(e)
    # the method lookups, one per method, made at the first call (none for get_feature_names_out: the core answers it)
    cells = {}
    for m, kind, _ in e["rust_methods"]:
        cell = prefix + rust_ident(m["name"], name).upper()
        cells[m["name"]] = cell
        if kind == "names":
            continue
        out.append("static %s: MethodCell = MethodCell::new(%s, %s);" % (cell, c_lit(name), c_lit(m["name"])))
    if cells:
        out.append("")
    names = Names(name, STRUCT_RESERVED)
    out += ["impl %s {" % name,
            "    /// A builder with every parameter at the Python class's default.",
            "    pub fn builder() -> %s {" % builder,
            "        %s::default()" % builder,
            "    }",
            ""]
    # lane FIX-TEMPLATES: a method or attribute whose Rust name the naming rule cannot give is LEFT with its reason
    # (reached by name through `as_estimator()`), never a raise
    for m, kind, detail in e["rust_methods"]:
        if m is data_fit:
            continue  # its builder's build(data) runs it (construct_input data)
        try:
            out += method_rs(e, m, kind, detail, cells[m["name"]], names)
        except (TemplateError, KeyError) as why:
            out += ["    // LEFT: %s.%s: %s" % (name, m["name"], " ".join(str(why).split())), ""]
    for a, typed in e["rust_attributes"]:
        try:
            out += attribute_rs(e, a, typed, names)
        except (TemplateError, KeyError) as why:
            out += ["    // LEFT: %s.%s: %s" % (name, a["name"], " ".join(str(why).split())), ""]
    out += ["    /// The fitted digest: 64 lowercase hex digits, the core's rule (refused in words in `fast` mode and before",
            "    /// a fit).",
            "    pub fn digest(&self) -> Result<String> {",
            "        self.inner.digest()",
            "    }",
            "",
            "    /// The training digest: 64 lowercase hex digits over the fit's training records ([`Estimator::training_digest`]).",
            "    pub fn training_digest(&self) -> Result<String> {",
            "        self.inner.training_digest()",
            "    }",
            "",
            "    /// Python's `numeric_mode_used()`: the numeric mode this model runs in.",
            "    pub fn numeric_mode_used(&self) -> Result<Mode> {",
            "        self.inner.numeric_mode_used()",
            "    }",
            "",
            "    /// Python's `vendor_used()`: the vendor of the column this model runs on.",
            "    pub fn vendor_used(&self) -> Result<Vendor> {",
            "        self.inner.vendor_used()",
            "    }",
            ""]
    if e["model_file"] is not None:
        # W2-GEN T-CR (ABI 11, the manifest's "model_file" / "model_format"): the core's model file of this class
        fmt = e.get("model_format")
        out += ["    /// Does the core serve this class's MODEL FILE (save / load)?",
                "    pub const HAS_MODEL_FILE: bool = %s;" % ("true" if e.get("model_file") else "false"),
                "",
                "    /// The format tag of its model file (None: no model file).",
                "    pub const MODEL_FORMAT: Option<&'static str> = %s;" % (
                    "Some(%s)" % rust_str(fmt) if isinstance(fmt, str) and fmt else "None"),
                ""]
    if e["model_file"] is not False:
        out += ["    /// The model file's bytes, Python's `save` format ([`Estimator::save`]).",
                "    pub fn save(&self) -> Result<Vec<u8>> {",
                "        self.inner.save()",
                "    }",
                "",
                "    /// The model file written to `path` ([`Estimator::save_to`]).",
                "    pub fn save_to(&self, path: impl AsRef<std::path::Path>) -> Result<()> {",
                "        self.inner.save_to(path)",
                "    }",
                "",
                "    /// A fitted `%s` from a model file's bytes (a file Python saved included; one of another class is" % name,
                "    /// refused in words), on `device` (None: the library's column) ([`Estimator::load`]).",
                "    pub fn load(bytes: &[u8], device: Option<Device>) -> Result<Self> {",
                "        Ok(%s { inner: Estimator::load_static(%s, bytes, device)? })" % (name, c_lit(name)),
                "    }",
                "",
                "    /// [`Self::load`] from a file.",
                "    pub fn load_from(path: impl AsRef<std::path::Path>, device: Option<Device>) -> Result<Self> {",
                "        Ok(%s { inner: Estimator::load_from_static(%s, path.as_ref(), device)? })" % (name, c_lit(name)),
                "    }",
                ""]
    out += ["    /// scikit-learn's `clone`: a new unfitted `%s` with these parameters ([`Estimator::clone_unfitted`])." % name,
            "    pub fn clone_unfitted(&self) -> Result<Self> {",
            "        Ok(%s { inner: self.inner.clone_unfitted()? })" % name,
            "    }",
            "",
            "    /// The warnings the last fit left, in Python's words.",
            "    pub fn warnings(&self) -> &[Warning] {",
            "        self.inner.warnings()",
            "    }",
            "",
            "    /// The fitted state as plain data ([`Estimator::save_state`]).",
            "    pub fn save_state(&self) -> Result<SavedState> {",
            "        self.inner.save_state()",
            "    }",
            "",
            "    /// A fitted `%s` made again from a state it saved ([`Estimator::restore_state`]); a state of another" % name,
            "    /// estimator is refused.",
            "    pub fn restore_state(saved: &SavedState) -> Result<Self> {",
            "        if saved.estimator() != %s {" % rust_str(name),
            "            return Err(Error::adapter(\"TypeError\", format!(\"a saved {} state is no %s\", saved.estimator())));" % name,
            "        }",
            "        Ok(%s { inner: Estimator::restore_state(saved)? })" % name,
            "    }",
            "",
            "    /// The devices its family has kernels for (the manifest's).",
            "    pub fn devices() -> &'static [&'static str] {",
            "        &[%s]" % ", ".join(rust_str(d) for d in e["devices"]),
            "    }",
            "",
            "    /// The numeric modes its family has kernels for (the manifest's).",
            "    pub fn modes() -> &'static [&'static str] {",
            "        &[%s]" % ", ".join(rust_str(x) for x in e["modes"]),
            "    }",
            "",
            "    /// The generic estimator under it (methods by name, set_params, get_param, ...).",
            "    pub fn as_estimator(&self) -> &Estimator {",
            "        &self.inner",
            "    }",
            "",
            "    /// The generic estimator under it, mutably.",
            "    pub fn as_estimator_mut(&mut self) -> &mut Estimator {",
            "        &mut self.inner",
            "    }",
            "",
            "    /// The generic estimator under it, by value.",
            "    pub fn into_estimator(self) -> Estimator {",
            "        self.inner",
            "    }",
            "",
            "    /// Frees the core state now and reports the status.",
            "    pub fn close(self) -> Result<()> {",
            "        self.inner.close()",
            "    }",
            "}",
            "",
            "impl From<&%s> for Value {" % name,
            "    /// The estimator as a nested estimator value (its handle; the core clones its settings).",
            "    fn from(e: &%s) -> Value {" % name,
            "        Value::from(&e.inner)",
            "    }",
            "}",
            ""]
    if held:
        # lane adapt2: the type borrows its held arrays ('p); an estimator made otherwise (load, restore, clone) holds none
        fixed = []
        for line in out:
            if line == "pub struct %s {" % name:
                fixed += ["pub struct %s<'p> {" % name, "    inner: Estimator,",
                          "    /// The arrays the construction keeps (the caller's, borrowed for the estimator's life).",
                          "    held: Vec<ArrayRef<'p>>,"]
                continue
            if line == "    inner: Estimator," and fixed and fixed[-1].startswith("    held:"):
                continue
            line = line.replace("impl %s {" % name, "impl<'p> %s<'p> {" % name)
            line = line.replace("impl From<&%s> for Value {" % name, "impl<'p> From<&%s<'p>> for Value {" % name)
            line = line.replace("fn from(e: &%s) -> Value {" % name, "fn from(e: &%s<'p>) -> Value {" % name)
            if line.strip().startswith("Ok(%s { inner: " % name) and line.endswith(" })"):
                line = line[:-3] + ", held: Vec::new() })"
            fixed.append(line)
        # adapters4 (genfix4 G4-2): another estimator's method may take this one and pass its held arrays (HeldArrays)
        fixed += ["impl<'p> HeldArrays for %s<'p> {" % name,
                  "    fn held_arrays(&self) -> &[ArrayRef<'_>] {",
                  "        &self.held",
                  "    }",
                  "",
                  "    fn held_value(&self) -> Value {",
                  "        Value::from(self)",
                  "    }",
                  "}",
                  ""]
        out = fixed
    return out


def estimators_text(plans):
    plans = _plans_of(plans)
    estimators, left = rust_offered(plans)
    words = plans["words"]
    out = ["// SPDX-License-Identifier: Apache-2.0",
           "//! " + GENERATED,
           "//! From capi/mojolearn_api.json: one struct per estimator the C library serves, made by a builder with",
           "//! the Python class's parameters, with one method per method and one accessor per fitted attribute",
           "//! (read by name: the core knows where each is stored). Regenerate with",
           "//! `python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang rust`.",
           "//!"]
    out += plan.header_lines(left, "//!")
    out += ["#![forbid(unsafe_code)]",
            "// the naming rule keeps a Python class name as it is (PCA, TSNE)",
            "#![allow(clippy::upper_case_acronyms)]",
            "// one generated form for every method: `'a` names the borrow of every input, also where one could be elided",
            "#![allow(clippy::needless_lifetimes)]",
            "",
            "#[allow(unused_imports)]",
            "use crate::runtime::{",
            "    Device, Element, Error, Estimator, FunctionOutput, Labels, Matrix, MatrixViewMut, MethodCell, Mode,",
            "    NdArray, Options, Outputs, ParamValue, Params, Result, SavedState, Target, Value, Vendor, View, Warning,",
            "    AdmitResult, ArrayRef, SparseMatrix, SparseOutput, HeldArrays,",
            # (lane adapter-split-key: a split method's per-output form)
            "    PerOutput,",
            "};",
            "#[allow(unused_imports)]",
            "use crate::runtime::{dict_of, output_reals, output_wholes, rows_of, tuple_of, tuple_rows};",
            "",
            "/// The estimator schema these wrappers were generated from: the linked library must be of the same",
            "/// (`mojolearn_core_schema_hash`), else every construction is refused in words.",
            "pub const SCHEMA_HASH: i64 = %s;" % rust_i64(int(words["schema_hash"]), "schema_hash"),
            "",
            "/// The Mojolearn package version these wrappers were generated with (the manifest's `package_version`).",
            "pub const PACKAGE_VERSION: &str = %s;" % rust_str(str(words["package_version"] or "")),
            ""]
    seen = set()
    constructors = [e for e in estimators if e["constructs"]]
    estimators = [e for e in estimators if not e["constructs"]]
    OFFERED_TYPES.clear()
    # (lane adapt2: a type that borrows held arrays, plan "held", is not made from a bare state: Estimator there)
    OFFERED_TYPES.update(e["name"] for e in estimators if not e["held"])
    for e in estimators:
        # lane W2-GEN T-CR: a name collision or a form Rust cannot express LEAVES the estimator with its reason
        taken = [n for n in (e["name"], e["name"] + "Builder") if n in seen]
        if taken:
            out += ["// LEFT: %s: the Rust name %s is taken" % (e["name"], taken[0]), ""]
            continue
        try:
            lines = estimator_rs(e)
        except (TemplateError, KeyError, TypeError, ValueError) as why:
            out += ["// LEFT: %s: %s" % (e["name"], " ".join(str(why).split())), ""]
            continue
        seen.update((e["name"], e["name"] + "Builder"))
        record("crate", "type %s" % e["name"], e["name"], e["name"])
        record("crate", "type %sBuilder" % e["name"], e["name"], e["name"] + "Builder")
        out += lines
    # lane wire-gen (C56): "<Class>.<method>" is `<Class>::<method>(params)`: the state made by the ENTRY's name (its
    # own params, defaults and checks), a <Class>
    by_class = {}
    for e in constructors:
        cls, method = e["constructs"]
        if cls not in seen:
            out += ["// LEFT: %s: its class %s has no Rust struct in this file" % (e["name"], cls), ""]
            continue
        by_class.setdefault(cls, []).append((e, method))
    for cls, items in by_class.items():
        out.append("impl %s {" % cls)
        names = Names("%s (constructors)" % cls, STRUCT_RESERVED)
        for e, method in items:
            try:
                ident = names.take(rust_ident(method, e["name"]), "constructor %s" % e["name"])
            except TemplateError as why:
                out += ["    // LEFT: %s: %s" % (e["name"], " ".join(str(why).split())), ""]
                continue
            out += doc("Python's `%s.%s(...)`: %s Its parameters (by their Python names, the core checks them): %s." % (
                cls, method, str(e.get("doc", "")).rstrip(".") + ".",
                ", ".join("`%s`" % p["name"] for p in e["params"]) or "none"), "    ")
            out += ["    pub fn %s(params: Params) -> Result<%s> {" % (ident, cls),
                    "        Ok(%s { inner: Estimator::make_static(%s, params)? })" % (cls, c_lit(e["name"])),
                    "    }", ""]
        out += ["}", ""]
    return "\n".join(out).rstrip("\n") + "\n"


# ---- functions.rs and constants.rs: one Rust module per public module ---------------------------------------------

def module_path(module, where):
    return tuple(rust_ident(seg, where) for seg in module.split(".")) if module else ()


def tree_of(items, where):
    root = {"items": [], "mods": {}}
    for module, item in items:
        node = root
        for seg in module_path(module, where):
            node = node["mods"].setdefault(seg, {"items": [], "mods": {}})
        node["items"].append(item)
    return root


def rust_functions(plans):
    out, left = [], []
    for f in plans["functions"]:
        if f.get("c_pending"):
            left.append((f["path"], None, "C path: %s" % f["c_pending"]))
        else:
            out.append(f)
    return out, left


def function_rs(f, ind, names):
    where = "function %s" % f["path"]
    ident = names.take(rust_ident(f["name"], where), where, f["name"])
    struct = camel(f["name"], where)
    if struct in names.used and f["name"] != f["name"].lower():
        struct += "Upper"  # the naming rule (Names.take), in the call builder's CamelCase (lane FIX-TEMPLATES)
    struct = names.take(struct, where + " (its call builder)")
    cell = names.take("F_" + ident.upper(), where + " (its id)")
    arrays = {a["name"]: a for a in f["arrays"]}
    params = {p["name"]: p for p in f["params"]}
    required, optional = [], []
    call_names = Names(struct, CALL_RESERVED)
    sig_names = {x["name"] for x in f["signature"]}
    outs = []
    arg_core = {}
    for s in f["signature"]:
        n = s["name"]
        # NAMING RULE (orchestrator, wave-1 wiring): two arguments that differ only in letter case (kpss_test's
        # `d` and `D`) give one Rust name; the one with capitals takes the suffix `_upper` (d, d_upper)
        stem = rust_ident(n, "%s(%s)" % (f["path"], n))
        if n != n.lower() and n.lower() in sig_names:
            stem += "_upper"
        # lane adapter-fix (2026-12-06; Go's train_test_split `arrays` met its wrapper's local): THE ARGUMENT RULE. An
        # argument named as the call builder's own methods or the wrapper's local (`call`, `keyword`: CALL_RESERVED)
        # takes a trailing `_`, as a keyword does, where it was refused (the function then LEFT)
        while stem in CALL_RESERVED:
            stem += "_"
        arg = call_names.take(stem, "argument %s" % n)
        arg_core[arg] = n  # lane adapter-names: its core name, for the docs of a renamed argument
        filled = f["filled_all"]
        if filled and n == filled[0] and len(filled[1]) == 1 and len(filled[2]) == 1:
            # lane adapt2 (misc-b2 W-DIGEST, plan "filled_all"): the value of any structure (DigestValue); one numeric
            # array goes as itself, any other value as the one encoder's structure text and its arrays
            stmt = ("match digest_parts(%s) { DigestParts::Whole(a) => call.array(%s, a), DigestParts::Parts { "
                    "structure, items } => { for a in items { call.array(%s, a); } call.value(%s, "
                    "Value::Text(structure)); } }" % (arg, c_lit(n), c_lit(filled[1][0]), c_lit(filled[2][0])))
            required.append((arg, "&DigestValue<'a>", stmt, "the value (any structure: [`DigestValue`])", False))
            continue
        if s["array"]:
            a = arrays[n]
            dtypes = "/".join(str(d) for d in a.get("dtypes", []))
            if a.get("named"):
                # W2-GEN T-CR (an ARRAY LIST of named items): one array per item, keyed "<list>.<name>"
                item = (arg, "impl IntoIterator<Item = (&'a str, ArrayRef<'a>)>",
                        "for (item, array) in %s { call.array_named(%s, item, array); }" % (arg, rust_str(n)),
                        "the named arrays `%s` (%s), one per item" % (n, dtypes), a.get("optional", False))
            elif a.get("list"):
                # W2-GEN T-CR (an ARRAY LIST): the key repeated once per item, in order
                item = (arg, "impl IntoIterator<Item = ArrayRef<'a>>",
                        "for array in %s { call.array(%s, array); }" % (arg, c_lit(n)),
                        "the arrays `%s` (%s), in order" % (n, dtypes), a.get("optional", False))
            else:
                item = (arg, "impl Into<ArrayRef<'a>>", "call.array(%s, %s.into());" % (c_lit(n), arg),
                        "the array `%s` (%s)" % (n, dtypes), a.get("optional", False))
            parts = [x["name"] for x in f["arrays"] if x.get("part_of") == n]
            if parts:
                # lane forms-a (parity-large-a W-b, THE RECORD SENT AS ITS PARTS): `n` given as a record (read_smiles'
                # outputs): each part it holds sent under its name (record_part), the whole not given
                rec = call_names.take(stem + "_record", "argument %s (its record)" % n)
                optional.append((rec, "&'a Outputs", " ".join(
                    "if let Some(a) = record_part(%s, %s) { call.array(%s, a); }" % (rec, rust_str(p), c_lit(p))
                    for p in parts), "`%s` as a record of its parts (%s): read_smiles' outputs" % (
                        n, ", ".join(parts)), True))
        else:
            p = params[n]
            if p.get("dst_of"):
                # W2-GEN T-CR (Python's out=): the caller's buffer for that output, never a named value
                outs.append((arg, str(p["dst_of"])))
                continue
            typed = value_type(p)
            if typed is None:
                continue  # only None: its default
            ty, expr = typed
            item = (arg, ty, "call.value(%s, %s);" % (c_lit(n), expr % {"v": arg}),
                    "%s (default `%s`)" % (str(p["doc"]).rstrip("."), default_shown(p)), not p.get("required"))
        (optional if item[4] else required).append(item)
    pad = ind
    outs_doc = ", ".join("`%s` (%s)" % (o["name"], o["kind"]) for o in f["outputs"])
    out = doc(f["doc"], pad)
    # lane adapter-names: a renamed function (a class-scoped `Class.method`, a keyword) says its core name
    out += renamed_doc(f["path"], ident, pad, f["name"])
    out += ["%s///" % pad, "%s/// Its outputs: %s. Optional arguments through [`%s`]." % (pad, outs_doc or "none", struct)]
    # lane adapter-names: a renamed required argument (a keyword: use -> use_) gives its core name
    out += ["%s/// Argument `%s`: %s" % (pad, r[0], name_rule.renamed_doc(arg_core[r[0]])) for r in required
            if r[0] in arg_core and renamed_doc(arg_core[r[0]], r[0], pad)]
    out += ["%spub fn %s<'a>(%s) -> %s<'a> {" % (pad, ident, ", ".join("%s: %s" % (r[0], r[1]) for r in required),
                                                struct),
            "%s    let %scall = FunctionCall::new();" % (pad, "mut " if required else "")]
    out += ["%s    %s" % (pad, r[2]) for r in required]
    out += ["%s    %s { call }" % (pad, struct), "%s}" % pad, ""]
    out += ["%s/// The call of [`%s`]: its optional arguments, then [`%s::call`]." % (pad, ident, struct),
            "%s#[must_use]" % pad,
            "%spub struct %s<'a> {" % (pad, struct),
            "%s    call: FunctionCall<'a>," % pad,
            "%s}" % pad, "",
            "%simpl<'a> %s<'a> {" % (pad, struct)]
    for arg, ty, stmt, text, _ in optional:
        out += doc(text + ".", pad + "    ")
        out += renamed_doc(arg_core.get(arg, arg), arg, pad + "    ")  # lane adapter-names: a renamed keyword's core name
        out += ["%s    pub fn %s(mut self, %s: %s) -> Self {" % (pad, arg, arg, ty),
                "%s        let call = &mut self.call;" % pad,
                "%s        %s" % (pad, stmt),
                "%s        self" % pad,
                "%s    }" % pad, ""]
    for arg, output in outs:
        out += doc("Python's `out=`: output `%s` written into `dst` (its element count the core's answer for the call; "
                   "its element type the dst's); it is then not among the returned outputs." % output, pad + "    ")
        out += renamed_doc(arg_core.get(arg, arg), arg, pad + "    ")
        out += ["%s    pub fn %s<T: ArrayElement>(mut self, dst: &'a mut [T]) -> Self {" % (pad, arg),
                "%s        self.call.out(%s, dst);" % (pad, c_lit(output)),
                "%s        self" % pad,
                "%s    }" % pad, ""]
    out += ["%s    /// Any other keyword by its Python name (the core refuses an unknown one in Python's words)." % pad,
            "%s    pub fn keyword(mut self, name: &str, value: impl Into<Value>) -> Self {" % pad,
            "%s        self.call.keyword(name, value.into());" % pad,
            "%s        self" % pad,
            "%s    }" % pad, "",
            "%s    /// Runs it: one `mojolearn_function_call` (the function found once per process, by its path)." % pad,
            "%s    pub fn call(self) -> Result<Outputs> {" % pad,
            "%s        self.call.run(&%s)" % (pad, cell),
            "%s    }" % pad,
            "%s}" % pad, "",
            # adapters4: an output of one RESULT field per key (genfix4 G4-1, FunctionOutput::Fields) or one allocated
            # in its input's float64 dtype (wire6 W6-6, matmul's product); lane forms-a: outputs in a container or cut
            # by their lengths (plan.container_of: FunctionOutput::Items / Rows / Parts)
            ("%sstatic %s: FunctionCell = FunctionCell::formed(%s, &[%s], &[%s], &[%s]);" % (
                pad, cell, c_lit(f["path"]), ", ".join(c_lit(n) for n in f["by_key_outputs"]),
                ", ".join("(%s, %s)" % (c_lit(o), c_lit(i)) for o, i in f["follows"]), function_forms(f))
             if function_forms(f) else
             "%sstatic %s: FunctionCell = FunctionCell::shaped(%s, &[%s], &[%s]);" % (
                pad, cell, c_lit(f["path"]), ", ".join(c_lit(n) for n in f["by_key_outputs"]),
                ", ".join("(%s, %s)" % (c_lit(o), c_lit(i)) for o, i in f["follows"]))
             if f["by_key_outputs"] or f["follows"] else
             "%sstatic %s: FunctionCell = FunctionCell::new(%s);" % (pad, cell, c_lit(f["path"]))), ""]
    return out


def function_forms(f):
    """The OutputForm items of a function (lane forms-a; runtime apply_forms): each output the plan presents in a
    container or cuts by its lengths output, joined, or "" when none."""
    items = []
    bools = set(f.get("bool_outputs") or [])
    for o in f["outputs"]:
        # lane forms-a round 2 (lane wiring-core's function output keys): a flag (bool_outputs), NEW states with their
        # families output (state_family), one handle of a known family (handle_family / given_param)
        if o["name"] in bools:
            items.append("OutputForm { name: %s, boolean: true, ..OutputForm::BASE }" % rust_str(o["name"]))
            continue
        if o.get("state_family"):
            items.append("OutputForm { name: %s, family: %s, ..OutputForm::BASE }" % (
                rust_str(o["name"]), rust_str(o["state_family"])))
            continue
        if "handle_family" in o:
            items.append("OutputForm { name: %s, handle: true, handle_family: %d, given: %s, ..OutputForm::BASE }" % (
                rust_str(o["name"]), int(o["handle_family"]), rust_str(o.get("given_param") or "")))
            continue
        cf = o.get("container_form")
        if cf is None or (cf["container"] not in ("tuple", "list") and not cf["split_by"]):
            continue
        ends = {True: 1, "offsets": 2}.get(o.get("split_ends"), 0)
        items.append("OutputForm { name: %s, items: &[%s], rows: %s, width: %d, by: %s, minus: %d, ends: %d, "
                     "..OutputForm::BASE }" % (
                         rust_str(o["name"]), ", ".join(rust_str(t) for t in cf["item_types"]),
                         "true" if cf["rows"] else "false", container_width(cf), rust_str(cf["split_by"] or ""),
                         int(o.get("split_minus", 0) or 0), ends))
    return ", ".join(items)


def emit_functions(node, ind, where):
    out = []
    names = Names(where)
    if node["items"]:
        out += ["%s#[allow(unused_imports)]" % ind,
                "%suse crate::runtime::{ArrayElement, ArrayRef, FunctionCall, FunctionCell, Outputs, Result, Value};"
                % ind,
                "%s#[allow(unused_imports)]" % ind,
                "%suse crate::runtime::{digest_parts, DigestParts, DigestValue};"
                % ind,
                "%s#[allow(unused_imports)]" % ind,
                "%suse crate::runtime::{record_part, OutputForm};" % ind, ""]
    for f in node["items"]:
        # lane FIX-TEMPLATES: a function the Rust form cannot name or map is LEFT with its reason, never a raise
        try:
            out += function_rs(f, ind, names)
        except (TemplateError, KeyError) as why:
            out += ["%s// LEFT: %s: %s" % (ind, f["path"], " ".join(str(why).split())), ""]
    for seg, child in node["mods"].items():
        names.take(seg, "module %s" % seg)
        out += ["%s/// The public module `%s`." % (ind, seg), "%spub mod %s {" % (ind, seg)]
        out += emit_functions(child, ind + "    ", where + "." + seg)
        out += ["%s}" % ind, ""]
    return out


def functions_text(plans):
    plans = _plans_of(plans)
    functions, left = rust_functions(plans)
    out = ["// SPDX-License-Identifier: Apache-2.0",
           "//! " + GENERATED,
           "//! From capi/mojolearn_api.json: every public function the C library serves, in the module of its public",
           "//! path. A wrapper takes the required arrays and parameters; the call builder it returns takes the",
           "//! optional ones; `call()` runs it. Arrays are borrowed views (no copy); the outputs come back by name.",
           "//!"]
    if not functions:
        out.append("//! The schema of this build serves no function yet.")
    out += plan.header_lines(left, "//!")
    out += ["#![forbid(unsafe_code)]",
            "// a wrapper takes every required argument of the Python function, as many as it has",
            "#![allow(clippy::too_many_arguments)]",
            ""]
    # lane wire-gen (G0 "result_class"): Python's result class of a function's RESULT, as a Rust name of the same
    # fields ([`Outputs`]: get by name, nested(part, field) for a part's), declared once per class at the crate path
    classes = []
    top = {f["name"] for f in functions if not f["module"]}
    for f in functions:
        rc = f.get("result_class")
        if isinstance(rc, dict) and re.match(r"^[A-Z][A-Za-z0-9]*$", str(rc.get("name"))) and rc["name"] not in classes \
                and rc["name"] not in top:
            classes.append(rc["name"])
            record("functions", "type %s" % rc["name"], rc["name"], rc["name"])
            out += doc("Python's `%s`: the outputs of `%s` by name%s." % (
                rc["name"], f["path"], "; its parts (%s) are `nested(part, field)`" % ", ".join(
                    str(p.get("attribute")) for p in rc.get("parts") or []) if rc.get("parts") else ""))
            out += ["pub type %s = crate::Outputs;" % rc["name"], ""]
    out += emit_functions(tree_of([(f["module"], f) for f in functions], "functions"), "", "functions")
    out += verify_rust(plans["verify"], {f["name"] for f in functions if not f["module"]})
    return "\n".join(out).rstrip("\n") + "\n"


#: the doc line of each verify column (rustdoc: every public field is documented, `#![deny(missing_docs)]`)
VERIFY_FIELD_DOCS = {"lane": "The lane: the estimator's class name or the function's path.",
                     "kind": "\"estimator\" or \"function\".",
                     "outcome": "\"matched\", \"differs\", \"owed\", \"refused\", \"not_on_column\" or \"unstable\".",
                     "digest": "The digest the lane got (empty: none).",
                     "expected": "The reference recorded for the lane (empty: none yet).",
                     "text": "A refusal's or a note's words (empty: none).",
                     "name": "The estimator's class name or the function's path.",
                     "fixture": "Whether it has a conformance fixture or succeeding case.",
                     "reference": "Whether a reference is recorded for its lane.",
                     "why": "Why it has no lane (empty when it has one)."}


def verify_rust(verify, top_level):
    """ABI 12 (lane CORE-VERIFY): `functions::verify(tamper)` and `functions::verify_coverage()`, from the manifest's
    "verify" tables: one call each (src/runtime.rs `verify_columns`: the C call under the process lock, the RESULT's
    fields read by name), one struct row per lane, the outcome and kind codes as the manifest's words. Nothing is
    compared or hashed here. [] for a manifest without the tables."""
    if not verify:
        return []
    clash = sorted(top_level & {"verify", "verify_coverage"})
    if clash:
        raise TemplateError("a top-level function named %s collides with the generated verify()" % clash)

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise TemplateError("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "[%s]" % ", ".join(rust_str(w) for w, _ in ordered), len(ordered)

    outcomes, n_outcomes = words(verify["outcomes"])
    kinds, n_kinds = words(verify["kinds"])
    out = ["", "// ---- THE CORE VERIFY (ABI 12; the manifest's \"verify\" tables; runtime.rs verify_columns)", "",
           "const VERIFY_OUTCOMES: [&str; %d] = %s;" % (n_outcomes, outcomes),
           "const VERIFY_KINDS: [&str; %d] = %s;" % (n_kinds, kinds),
           "const VERIFY_TAMPER: i64 = %d;" % verify["tamper"], "",
           "fn verify_word(words: &[&str], code: i64) -> String {",
           "    usize::try_from(code).ok().and_then(|i| words.get(i)).map_or_else(|| \"unknown\".to_string(), |w| (*w).to_string())",
           "}", "",
           "fn verify_texts(column: Option<&crate::runtime::VerifyColumn>) -> Vec<String> {",
           "    match column {",
           "        Some(crate::runtime::VerifyColumn::Texts(texts)) => texts.clone(),",
           "        _ => Vec::new(),",
           "    }",
           "}", "",
           "fn verify_ints(column: Option<&crate::runtime::VerifyColumn>) -> Vec<i64> {",
           "    match column {",
           "        Some(crate::runtime::VerifyColumn::Ints(ints)) => ints.clone(),",
           "        _ => Vec::new(),",
           "    }",
           "}", ""]
    for func, struct, fields, coverage, doc in (
            ("verify", "VerifyRow", verify["report"], False,
             ["/// Verify this library's bits: every estimator and function lane of the core's verify runs on its small",
              "/// fixture, and the core compares its digest with the one reference recorded for the lane (the same on",
              "/// every device in identical mode). With `tamper`, each lane's first input word is changed by one unit in",
              "/// its last place first. One row per lane. Only `\"matched\"` is a pass: an `\"owed\"` lane has no",
              "/// recorded reference yet, so it is not verified."]),
            ("verify_coverage", "VerifyCoverageRow", verify["coverage"], True,
             ["/// Which estimators and functions the verify covers: one row per estimator and function, whether it has a",
              "/// verify lane, a fixture, a digest and a recorded reference, and why it has no lane."])):
        out += ["/// One row of [`%s`]." % func, "#[derive(Debug, Clone, PartialEq, Eq)]", "pub struct %s {" % struct]
        for name, kind in fields:
            rtype = "String" if kind == "text" or name in ("kind", "outcome") else ("bool" if coverage else "i64")
            record(struct, "field %s" % name, name, rust_ident(name, "verify column", "field"))
            out += ["    /// %s" % VERIFY_FIELD_DOCS.get(name, "The `%s` column." % name),
                    "    pub %s: %s," % (rust_ident(name, "verify column"), rtype)]
        out += ["}", ""]
        out += doc
        signature = "pub fn %s(%s) -> crate::Result<Vec<%s>> {" % (func, "" if coverage else "tamper: bool", struct)
        flags = "0" if coverage else "if tamper { VERIFY_TAMPER } else { 0 }"
        out += [signature,
                "    let columns = crate::runtime::verify_columns(%s, %s, &[%s])?;" % (
                    "true" if coverage else "false", flags, ", ".join("c%s" % rust_str(n) for n, _ in fields))]
        first = None
        for k, (name, kind) in enumerate(fields):
            reader = "verify_texts" if kind == "text" else "verify_ints"
            out.append("    let c%d = %s(columns.get(%d));" % (k, reader, k))
            if first is None:
                first = "c%d" % k
        out += ["    Ok((0..%s.len())" % first, "        .map(|i| %s {" % struct]
        for k, (name, kind) in enumerate(fields):
            if kind == "text":
                value = "c%d.get(i).cloned().unwrap_or_default()" % k
            elif name == "outcome":
                value = "verify_word(&VERIFY_OUTCOMES, c%d.get(i).copied().unwrap_or(-1))" % k
            elif name == "kind":
                value = "verify_word(&VERIFY_KINDS, c%d.get(i).copied().unwrap_or(-1))" % k
            elif coverage:
                value = "c%d.get(i).copied().unwrap_or(0) != 0" % k
            else:
                value = "c%d.get(i).copied().unwrap_or(0)" % k
            out.append("            %s: %s," % (rust_ident(name, "verify column"), value))
        out += ["        })", "        .collect())", "}", ""]
    return out


def const_value(v, where):
    """A ConstValue expression of any JSON value."""
    if v is None:
        return "crate::runtime::ConstValue::None"
    if isinstance(v, bool):
        return "crate::runtime::ConstValue::Bool(%s)" % ("true" if v else "false")
    if is_int(v):
        return "crate::runtime::ConstValue::Int(%s)" % rust_i64(v, where)
    if isinstance(v, float):
        return "crate::runtime::ConstValue::Float(%s)" % rust_f64(v, where)
    if isinstance(v, str):
        return "crate::runtime::ConstValue::Text(%s)" % rust_str(v)
    if isinstance(v, list):
        return "crate::runtime::ConstValue::List(&[%s])" % ", ".join(const_value(x, where) for x in v)
    if isinstance(v, dict):
        return "crate::runtime::ConstValue::Dict(&[%s])" % ", ".join(
            "(%s, %s)" % (rust_str(k), const_value(x, where)) for k, x in v.items())
    raise TemplateError("%s: a value the Rust template does not map: %r" % (where, v))


def const_typed(c, where):
    """(Rust type, expression) of a public constant: one Rust type where its value has one, else a ConstValue."""
    v = c["value"]
    if c.get("form") == "pairs":
        if isinstance(v, list) and all(isinstance(x, list) and len(x) == 2 and (x[0] is None or isinstance(x[0], str))
                                       and is_int(x[1]) for x in v):
            return "&[(Option<&str>, i64)]", "&[%s]" % ", ".join(
                "(%s, %s)" % ("None" if a is None else "Some(%s)" % rust_str(a), rust_i64(b, where)) for a, b in v)
        return "crate::runtime::ConstValue", const_value(v, where)
    if isinstance(v, bool):
        return "bool", "true" if v else "false"
    if is_int(v):
        return "i64", rust_i64(v, where)
    if isinstance(v, float):
        return "f64", rust_f64(v, where)
    if isinstance(v, str):
        return "&str", rust_str(v)
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        return "&[&str]", "&[%s]" % ", ".join(rust_str(x) for x in v)
    if isinstance(v, list) and v and all(is_int(x) for x in v):
        return "&[i64]", "&[%s]" % ", ".join(rust_i64(x, where) for x in v)
    if isinstance(v, list) and v and all(is_num(x) for x in v):
        return "&[f64]", "&[%s]" % f64s(v, where)
    if isinstance(v, dict) and v and all(is_int(x) for x in v.values()):
        return "&[(&str, i64)]", "&[%s]" % ", ".join("(%s, %s)" % (rust_str(k), rust_i64(x, where)) for k, x in v.items())
    if isinstance(v, dict) and v and all(isinstance(x, str) for x in v.values()):
        return "&[(&str, &str)]", "&[%s]" % ", ".join("(%s, %s)" % (rust_str(k), rust_str(x)) for k, x in v.items())
    return "crate::runtime::ConstValue", const_value(v, where)


def emit_constants(node, ind, where):
    out = []
    names = Names(where)
    for c in node["items"]:
        w = "constant %s.%s" % (c["module"], c["name"])
        # lane adapter-names: the one name rule (a keyword or a non-identifier renamed, the docs giving the core name)
        ident = names.take(constant_ident(c["name"], w), w)
        ty, expr = const_typed(c, w)
        out += doc(c["doc"], ind)
        if ident != c["name"]:
            out += ["%s///" % ind, "%s/// %s" % (ind, name_rule.renamed_doc(c["full"] if c.get("full") else c["name"]))]
        out.append("%spub const %s: %s = %s;" % (ind, ident, ty, expr))
        out.append("")
    for seg, child in node["mods"].items():
        names.take(seg, "module %s" % seg)
        out += ["%s/// The public module `%s`." % (ind, seg), "%spub mod %s {" % (ind, seg)]
        out += emit_constants(child, ind + "    ", where + "." + seg)
        out += ["%s}" % ind, ""]
    return out


def constants_text(plans):
    constants = plans["constants"]
    out = ["// SPDX-License-Identifier: Apache-2.0",
           "//! " + GENERATED,
           "//! From capi/mojolearn_api.json: the public constants, in the module of their public path, typed where one",
           "//! Rust type holds the value, else as a [`ConstValue`](crate::ConstValue) table.",
           "#![forbid(unsafe_code)]",
           "#![allow(non_upper_case_globals)]",
           ""]
    if not constants:
        out.insert(4, "//! The schema of this build has no public constant.")
    out += emit_constants(tree_of([(c["module"], c) for c in constants], "constants"), "", "constants")
    return "\n".join(out).rstrip("\n") + "\n"


# ---- the conformance cases as Rust data -------------------------------------------------------------------------

#: the skip kinds whose estimator the C library refuses by name (C29); "spec" has no fit to replay; "no_refusal"
#: is served (its cases replay without the parameter refusal)
REFUSED_BY_NAME = ("c_pending", "unrouted")
WHOLE_SKIPS = REFUSED_BY_NAME + ("spec", "nested", "own_smoke")  # lanes E1a / W1C-GEN (gen_member_schema.py)


def case_value(kind, value, cols, where):
    if kind == "int":
        return "CaseValue::Int(%s)" % rust_i64(value, where)
    if kind == "float":
        return "CaseValue::Float(%s)" % rust_f64(value, where)
    if kind == "bool":
        return "CaseValue::Bool(%s)" % ("true" if value else "false")
    if kind == "str":
        return "CaseValue::Str(%s)" % rust_str(value)
    if kind in ("None", "none"):
        return "CaseValue::None"
    if kind == "numbers":
        return "CaseValue::Numbers(&[%s])" % f64s(value, where)
    if kind == "array":
        if cols:
            if not all(isinstance(row, list) and len(row) == int(cols) for row in value):
                raise TemplateError("%s: an array value whose rows are not %d numbers each" % (where, int(cols)))
            flat = [x for row in value for x in row]
            return "CaseValue::Array { data: &[%s], cols: %d }" % (f64s(flat, where), int(cols))
        if value and all(isinstance(row, list) for row in value):
            # rows given and no `cols`: the width of the rows (one width, numbers only)
            width = len(value[0])
            if not all(len(row) == width for row in value):
                raise TemplateError("%s: an array value whose rows differ in length" % where)
            return "CaseValue::Array { data: &[%s], cols: %d }" % (f64s([x for row in value for x in row], where),
                                                                   width)
        return "CaseValue::Array { data: &[%s], cols: 0 }" % f64s(value, where)
    raise TemplateError("%s: a conformance value of kind %r the Rust template does not map" % (where, kind))


def fixture_rs(name, fx):
    classes = fx.get("classes")
    if classes is None:
        classes = len(set(fx.get("y_codes", [])))
    return ("    Fixture {\n        name: %s,\n        rows: %d,\n        cols: %d,\n        x: &[%s],\n        y: &[%s],\n"
            "        y_codes: &[%s],\n        classes: %d,\n    }" % (
                rust_str(name), fx["rows"], fx["cols"], f64s(fx.get("x", []), name), f64s(fx.get("y", []), name),
                ", ".join(rust_i64(v, name) for v in fx.get("y_codes", [])), classes))


def stated_rs(kind, value, cols, where):
    """A conformance value read as its kind first (offer.py `stated_value`: a schema states a refusal's value as text,
    kind int value "3" is the int 3), then as its CaseValue; a value of no Rust form raises TemplateError, which the
    caller turns into a LEFT line (lane FIX-TEMPLATES)."""
    v, why = plan.stated_value(kind, value)
    if why:
        raise TemplateError("%s: %s" % (where, why))
    return case_value(kind, v, cols, where)


#: conformance.json "fit_form" by number (W2-GEN: 0 xy, 1 y_only, 2 label_counts, 3 y_column, 4 y_pairs)
FIT_FORMS = {0: "xy", 1: "y_only", 2: "label_counts", 3: "y_column", 4: "y_pairs"}


def before_fit_method(e, where):
    """The method a case's "before_fit" ("PARTIAL_FIT": the schema's conformance_before_fit, an X-less, keyword-free
    PARTIAL_FIT method) names: the estimator's one PARTIAL_FIT method without X (AUDIT-W2-GEN: tests/conformance.rs runs
    it by name first). None found, or two, is refused in words (the caller skips the case with that reason)."""
    found = [m["name"] for m in (e or {}).get("methods", [])
             if m.get("op") == "PARTIAL_FIT" and "X" not in [i["name"] for i in m.get("inputs", [])]]
    if len(found) != 1:
        raise TemplateError("%s: before_fit names an X-less PARTIAL_FIT method; the manifest has %s" % (
            where, ", ".join(found) or "none"))
    return found[0]


def case_rs(c, e=None):
    w = "conformance case %s" % c["name"]
    # AUDIT-W2-GEN: tests/conformance.rs replays fit_keywords (the fit's Options), before_fit (the X-less PARTIAL_FIT
    # method run first, by name) and the fit forms 3 y_column / 4 y_pairs (was LEFT by W2-GEN T-CR)
    form = c.get("fit_form", "xy")
    form = FIT_FORMS.get(form, form) if isinstance(form, int) else form
    if form not in ("xy", "y_only", "label_counts", "y_column", "y_pairs"):
        raise TemplateError("%s: fit_form %r, which tests/conformance.rs does not replay" % (w, form))
    before = "None" if not c.get("before_fit") else "Some(%s)" % rust_str(before_fit_method(e, w))
    fit_keywords = "&[%s]" % ", ".join("(%s, %s)" % (rust_str(v["param"]), stated_rs(v["kind"], v["value"], v.get("cols"), w))
                                       for v in c.get("fit_keywords", []))
    c = dict(c, fit_form=form)
    r = c.get("refusal")
    refusal = "None" if r is None else (
        "Some(Refusal { param: %s, value: %s, stage: %s, text: %s })" % (
            rust_str(r["param"]), stated_rs(r["kind"], r["value"], None, w), rust_str(r.get("stage", "")),
            rust_str(r["text"])))
    construct = "&[%s]" % ", ".join("(%s, %s)" % (rust_str(v["param"]), stated_rs(v["kind"], v["value"], v.get("cols"), w))
                                    for v in c.get("construct", []))
    dev = c.get("device")
    device = "None" if not dev else "Some(DeviceCase { param: %s, stage: %s, on_cpu: %s, on_gpu: %s })" % (
        rust_str(dev["param"]), rust_str(dev["stage"]), rust_str(dev["on_cpu"]["text"]), rust_str(dev["on_gpu"]["text"]))
    md = c.get("mode")
    mode = "None" if not md else "Some(ModeCase { param: %s, stage: %s, on_fast: %s })" % (
        rust_str(md["param"]), rust_str(md["stage"]), rust_str(md["on_fast"]["text"]))
    return ("    Case {\n        estimator: %s,\n        fixture: %s,\n        construct: %s,\n        refusal: %s,\n"
            "        unknown_keyword: %s,\n        labels: %s,\n        targets: %d,\n        digest: %s,\n"
            "        device: %s,\n        mode: %s,\n        fit_form: %s,\n        gpu_only: %s,\n"
            "        fit_keywords: %s,\n        before_fit: %s,\n    }" % (
                rust_str(c["name"]), rust_str(c.get("fixture", "shared")), construct, refusal,
                rust_str(str(c.get("unknown_keyword", ""))), "true" if c.get("labels") else "false",
                int(c.get("targets", 0)),
                "true" if c.get("digest") else "false", device, mode, rust_str(c.get("fit_form", "xy")),
                "true" if c.get("gpu_only") else "false", fit_keywords, before))


def number_word(v, where):
    """A case number: a JSON number, or "inf" / "-inf" / "nan" (gen_function_schema.py `_is_number_word`)."""
    if isinstance(v, str):
        words = {"inf": "f64::INFINITY", "-inf": "f64::NEG_INFINITY", "nan": "f64::NAN"}
        if v not in words:
            raise TemplateError("%s: %r is no number word (inf, -inf, nan)" % (where, v))
        return words[v]
    return rust_f64(v, where)


def number_words(values, where):
    return ", ".join(number_word(v, where) for v in values)


#: a case value's kind -> the Rust CaseValue made from its C words (gen_function_schema.py CASE_KINDS: the value
#: carries number / integer / text / tuple as mojolearn_function_call takes them)
def fn_case_value(v, where):
    kind = v.get("kind")
    # W2-GEN case kinds (gen_function_schema.py CASE_KINDS): "texts" 12 (MOJOLEARN_VALUE_TEXTS) and "integers" 11
    # (MOJOLEARN_VALUE_INTEGERS), each its own list (check_case validated them)
    if kind == "texts":
        return "CaseValue::Texts(&[%s])" % ", ".join(rust_str(s) for s in v.get("texts", []))
    if kind == "integers":
        return "CaseValue::Integers(&[%s])" % ", ".join(rust_i64(x, where) for x in v.get("integers", []))
    # each kind's own field, read as that kind (offer.py `stated_value`): a field of another JSON type (text where an
    # int is read) is the kind's value when it reads as one, else a TemplateError the caller turns into a LEFT line
    field = {"int": "integer", "float": "number", "bool": "integer", "str": "text", "numbers": "tuple"}.get(kind)
    raw = v.get(field) if field else None
    if kind == "bool" and raw is None:
        raw = v.get("number", 0)
    if kind == "float" and isinstance(raw, str) and raw.strip().lower() in ("inf", "-inf", "nan"):
        return "CaseValue::Float(%s)" % number_word(raw.strip().lower(), where)
    if kind == "numbers" and (raw is None or isinstance(raw, list)):
        return "CaseValue::Numbers(&[%s])" % number_words(raw or [], where)  # numbers, or the words inf / -inf / nan
    value, why = plan.stated_value(kind,{"int": 0, "float": 0.0, "bool": 0, "str": ""}.get(kind)
                                    if raw is None and kind != "None" else raw)
    if why:
        raise TemplateError("%s: value %s: %s" % (where, v.get("key"), why))
    if kind in ("int", "float", "bool", "str", "None"):
        return case_value(kind, value, None, where)
    raise TemplateError("%s: a function case value of kind %r the Rust template does not map" % (where, kind))


def fn_case_rs(c, where):
    """One inline case of a function (capi/tests/function_conformance.json `cases`, lane P3-W1B) as Rust data."""
    values = ", ".join("(%s, %s)" % (rust_str(v["key"]), fn_case_value(v, where)) for v in c.get("values", []))
    # AUDIT-W2-GEN: the W2 case fields replayed by tests/conformance.rs (were LEFT by W2-GEN T-CR): an array's dtype of
    # THE ONE table (U8 / U32 / I8 / C64 / C128 as numbers, complex as 2 x count (re, im) parts; TEXT as its strings),
    # its "shape" (rank 0 .. 8; empty: the rows x cols view); an expectation's exact text, dtype and shape. BF16 stays
    # LEFT: the crate has no bfloat16 element type (ArrayElement), so it cannot hand such an array as given.
    arrays = []
    for a in c.get("arrays", []):
        if a.get("dtype") not in CASE_ARRAY_DTYPES:
            raise TemplateError("%s: array %s has dtype %r (the Rust case form takes %s)"
                                % (where, a.get("key"), a.get("dtype"), " / ".join(sorted(CASE_ARRAY_DTYPES))))
        text = a["dtype"] == "TEXT"
        arrays.append("FnArray { key: %s, dtype: %s, rows: %d, cols: %d, data: &[%s], texts: &[%s], shape: &[%s] }" % (
            rust_str(a["key"]), rust_str(a["dtype"]), int(a["rows"]), int(a.get("cols", 0)),
            "" if text else number_words(a["data"], where),
            ", ".join(rust_str(s) for s in a["data"]) if text else "",
            ", ".join("%d" % int(e) for e in (a.get("shape") or []))))
    expect = []
    for x in c.get("expect", []):
        if x.get("dtype") is not None and x["dtype"] not in CASE_EXPECT_DTYPES:
            raise TemplateError("%s: expects %s of dtype %r, which the Rust case form does not name" % (
                where, x.get("name"), x["dtype"]))
        expect.append("FnExpect { name: %s, values: &[%s], tolerance: %s, text: %s, dtype: %s, shape: %s }" % (
            rust_str(x["name"]), number_words(x.get("values", []), where), number_word(x.get("tolerance", 0), where),
            "None" if x.get("text") is None else "Some(%s)" % rust_str(x["text"]),
            "None" if x.get("dtype") is None else "Some(%s)" % rust_str(x["dtype"]),
            "None" if x.get("shape") is None else "Some(&[%s])" % ", ".join("%d" % int(e) for e in x["shape"])))
    expect = ", ".join(expect)
    refusal = "None" if not c.get("refusal") else "Some(%s)" % rust_str(c["refusal"])
    return ("FnCase { source: %s, values: &[%s], arrays: &[%s], expect: &[%s], refusal: %s }"
            % (rust_str(c.get("source") or ""), values, ", ".join(arrays), expect, refusal))


def function_cases(plans, function_conformance):
    """capi/tests/function_conformance.json's entries, handed over by gen_adapters.py (`function_conformance=`), with
    their cases INLINE (values, arrays as data, expectations, refusal): tests/conformance.rs replays them. Its schema
    must be the manifest's."""
    if function_conformance is None:
        raise TemplateError("render needs function_conformance= (tools/ops/gen_adapters.py passes "
                            "capi/tests/function_conformance.json)")
    if function_conformance.get("schema_hash") != plans["words"]["schema_hash_or_none"]:
        raise TemplateError("capi/tests/function_conformance.json and capi/mojolearn_api.json are of different "
                            "schemas: rerun python3 tools/ops/gen_member_schema.py and gen_function_schema.py")
    by_path = {f["path"]: f for f in plans["functions"]}
    out, left = [], []
    for c in function_conformance.get("functions", []):
        f = by_path.get(c.get("function"))
        where = "function case %s" % c.get("function")
        if f is None:
            # lane W2-GEN T-CR: never a raise on conformance input: the entry is LEFT with its reason
            left.append((str(c.get("function")), "capi/tests/function_conformance.json names it, and the manifest "
                                                 "does not list it"))
            continue
        required = sum(1 for a in f["arrays"] if not a.get("optional"))
        r = c.get("refusal")
        refusal = "None"
        if r:
            # lane FIX-TEMPLATES: the stated value read as its kind (kind int, value "3": the int 3); a value of no
            # Rust form leaves the stated refusal out with a LEFT line, never a raise
            try:
                refusal = "Some(Refusal { param: %s, value: %s, stage: %s, text: %s })" % (
                    rust_str(r["param"]), stated_rs(r["kind"], r.get("value"), None, where),
                    rust_str(r.get("stage", "")), rust_str(r["text"]))
            except (ValueError, TypeError, KeyError) as why:
                left.append((c["function"], "its stated refusal: %s" % why))
        kept = []
        for n, k in enumerate(c.get("cases", [])):
            try:
                kept.append(fn_case_rs(k, where))
            except (ValueError, TypeError, KeyError) as why:
                left.append((c["function"], "case %d (%s): %s" % (n, k.get("source") or "", why)))
        cases = ",\n            ".join(kept)
        out.append("    FunctionCase {\n        path: %s,\n        skip: %s,\n        unknown_keyword: %s,\n"
                   "        required_arrays: %d,\n        owes_case: %s,\n        refusal: %s,\n"
                   "        twice: %s,\n        cases: &[%s],\n    }" % (
                       rust_str(c["function"]), "None" if not c.get("skip") else "Some(%s)" % rust_str(c["skip"]),
                       rust_str(c.get("unknown_keyword", "")), required, "true" if c.get("owes_case") else "false",
                       refusal, "true" if c.get("twice") else "false",
                       ("\n            " + cases + ",\n        ") if cases else ""))
    return out, left


CASE_TYPES = '''/// A construct or refusal value of a case.
#[derive(Clone, Copy, Debug)]
pub enum CaseValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(&'static str),
    None,
    Numbers(&'static [f64]),
    Array { data: &'static [f64], cols: usize },
    /// MOJOLEARN_VALUE_TEXTS (a function case's "texts")
    Texts(&'static [&'static str]),
    /// MOJOLEARN_VALUE_INTEGERS (a function case's "integers")
    Integers(&'static [i64]),
}

/// A fixture: X row-major, y, class codes and their count.
#[derive(Debug)]
pub struct Fixture {
    pub name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub x: &'static [f64],
    pub y: &'static [f64],
    pub y_codes: &'static [i32],
    pub classes: usize,
}

/// One value refused at a stage, with the core's exact text.
#[derive(Debug)]
pub struct Refusal {
    pub param: &'static str,
    pub value: CaseValue,
    pub stage: &'static str,
    pub text: &'static str,
}

/// The device case: the other column's device is refused with this text.
#[derive(Debug)]
pub struct DeviceCase {
    pub param: &'static str,
    pub stage: &'static str,
    pub on_cpu: &'static str,
    pub on_gpu: &'static str,
}

/// The mode case: a fast library refuses `identical` with this text.
#[derive(Debug)]
pub struct ModeCase {
    pub param: &'static str,
    pub stage: &'static str,
    pub on_fast: &'static str,
}

/// One estimator's cases.
#[derive(Debug)]
pub struct Case {
    pub estimator: &'static str,
    pub fixture: &'static str,
    pub construct: &'static [(&'static str, CaseValue)],
    pub refusal: Option<Refusal>,
    pub unknown_keyword: &'static str,
    pub labels: bool,
    pub targets: i64,
    pub digest: bool,
    pub device: Option<DeviceCase>,
    pub mode: Option<ModeCase>,
    /// How the case's fit is given its data (conformance.json "fit_form"): "xy" (X, and y where fit takes it),
    /// "y_only" (no X: a label transformer's fit(y)), "label_counts" (X a column of ones beside y).
    pub fit_form: &'static str,
    /// True when the fit needs a GPU kernel (IVFIndex): on a CPU library the fit is refused in words.
    pub gpu_only: bool,
    /// The fit's keywords (conformance.json "fit_keywords": the schema's conformance_fit keywords).
    pub fit_keywords: &'static [(&'static str, CaseValue)],
    /// The X-less PARTIAL_FIT method every fit of the case runs first, by name (conformance.json "before_fit").
    pub before_fit: Option<&'static str>,
}

/// An array of a function case: its key, dtype word (F32 / F64 / I32 / I64 / U8 / U32 / I8 / C64 / C128 / TEXT), rows,
/// cols (0: a vector), elements (numbers; complex: 2 x count (re, im) parts; TEXT: `texts`) and extents (empty: the
/// rows x cols view).
#[derive(Debug)]
pub struct FnArray {
    pub key: &'static str,
    pub dtype: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub data: &'static [f64],
    pub texts: &'static [&'static str],
    pub shape: &'static [usize],
}

/// An expected output: its name, values and tolerance (0: the same bits); a TEXT field's exact first value; the
/// field's dtype word and extents where the case states them.
#[derive(Debug)]
pub struct FnExpect {
    pub name: &'static str,
    pub values: &'static [f64],
    pub tolerance: f64,
    pub text: Option<&'static str>,
    pub dtype: Option<&'static str>,
    pub shape: Option<&'static [usize]>,
}

/// One inline case of a function: its values and arrays, then its expectations or its exact refusal text.
#[derive(Debug)]
pub struct FnCase {
    pub source: &'static str,
    pub values: &'static [(&'static str, CaseValue)],
    pub arrays: &'static [FnArray],
    pub expect: &'static [FnExpect],
    pub refusal: Option<&'static str>,
}

/// One function's generic case: the unknown keyword, the schema's refusal, its inline cases (none: owes_case), and
/// whether the same call twice gives the same outputs.
#[derive(Debug)]
pub struct FunctionCase {
    pub path: &'static str,
    pub skip: Option<&'static str>,
    pub unknown_keyword: &'static str,
    pub required_arrays: usize,
    pub owes_case: bool,
    pub refusal: Option<Refusal>,
    pub twice: bool,
    pub cases: &'static [FnCase],
}
'''


def cases_text(conformance, plans, function_conformance):
    plans = _plans_of(plans)
    estimators, _ = rust_offered(plans)
    fits = {e["name"] for e in estimators if any(k == "fit" for _, k, _ in e["rust_methods"])}
    reasons = {e["name"]: e["reason"] for e in plans["estimators"]}
    by_name = {e["name"]: e for e in plans["estimators"]}
    fixtures = conformance.get("fixtures", {"shared": conformance.get("fixture")})
    # W2-GEN T-CR: a fixture the Rust Fixture cannot hold (no rows / cols, a non-numeric x: records, series_times) is
    # LEFT with its reason, and the cases naming it are skipped (never a raise)
    fixture_rows, fixture_left = [], {}
    for k, v in fixtures.items():
        try:
            fixture_rows.append(fixture_rs(k, v))
        except (ValueError, TypeError, KeyError, AttributeError) as why:
            fixture_left[k] = " ".join(str(why).split())
    skipped, refused, cases, construct_only = [], [], [], []
    for c in conformance["estimators"]:
        skip = c.get("skip")
        if c.get("fixture", "shared") in fixture_left and skip not in WHOLE_SKIPS:
            skipped.append((c["name"], "LEFT: its fixture %s: %s" % (c.get("fixture", "shared"),
                                                                     fixture_left[c.get("fixture", "shared")])))
            continue
        if skip in WHOLE_SKIPS:
            skipped.append((c["name"], skip))
            if skip in REFUSED_BY_NAME:
                refused.append(c["name"])
            if skip == "spec":
                # a specification (a GP kernel, a scorer): no fit; what the runner can replay is its construction
                # with the defaults (lane A3-RUST)
                construct_only.append(c["name"])
        elif c["name"] not in fits:
            skipped.append((c["name"], reasons.get(c["name"]) or "its fit is not offered by the Rust adapter"))
        else:
            # lane FIX-TEMPLATES: a case whose values have no Rust form is SKIPPED with its reason, never a raise
            try:
                cases.append(case_rs(c, by_name.get(c["name"])))
            except (ValueError, TypeError, KeyError) as why:
                skipped.append((c["name"], "LEFT: the Rust case form: %s" % why))
    out = ["// SPDX-License-Identifier: Apache-2.0",
           "//! " + GENERATED,
           "//! The language-neutral conformance cases (capi/tests/conformance.json, capi/tests/function_conformance.json)",
           "//! as Rust data: tests/conformance.rs replays them. `SKIPPED` lists the estimators with no case here and why.",
           "#![allow(dead_code)]",
           "",
           CASE_TYPES,
           "pub const SCHEMA_HASH: i64 = %s;" % rust_i64(int(conformance["schema_hash"]), "schema_hash"),
           "",
           "pub static FIXTURES: &[Fixture] = &[",
           (",\n".join(fixture_rows) + ",") if fixture_rows else "",
           "];",
           "",
           "/// The fixtures the Rust Fixture cannot hold, each with its reason (their cases are in SKIPPED).",
           "pub static FIXTURES_LEFT: &[(&str, &str)] = &[",
           "\n".join("    (%s, %s)," % (rust_str(n), rust_str(why)) for n, why in fixture_left.items()),
           "];",
           "",
           "pub static CASES: &[Case] = &[",
           (",\n".join(cases) + ",") if cases else "",
           "];",
           "",
           "pub static SKIPPED: &[(&str, &str)] = &[",
           "\n".join("    (%s, %s)," % (rust_str(n), rust_str(why)) for n, why in skipped),
           "];",
           "",
           "pub static REFUSED_BY_NAME: &[&str] = &[%s];" % ", ".join(rust_str(n) for n in refused),
           "",
           "/// The specifications (skip \"spec\": no fit): each constructs with its defaults.",
           "pub static CONSTRUCT_ONLY: &[&str] = &[%s];" % ", ".join(rust_str(n) for n in construct_only),
           ""]
    fcases, fleft = function_cases(plans, function_conformance)
    out += ["pub static FUNCTION_CASES: &[FunctionCase] = &[",
            (",\n".join(fcases) + ",") if fcases else "",
            "];",
            "",
            "/// The function cases (or stated refusals) the Rust case form cannot carry, each with its reason: not",
            "/// replayed here (lane FIX-TEMPLATES; never dropped in silence).",
            "pub static FUNCTION_LEFT: &[(&str, &str)] = &["]
    out += ["    // LEFT: %s: %s\n    (%s, %s)," % (n, " ".join(why.split()).replace("*/", "* /"), rust_str(n),
                                                   rust_str(why)) for n, why in fleft]
    out.append("];")
    out += split_cases_rs(conformance, estimators)
    return "\n".join(out) + "\n"


def split_cases_rs(conformance, estimators):
    """Lane adapter-split-key: capi/tests/conformance.json "split_outputs" (split_by_attribute) as one generated
    function, `split_cases()`: each case builds its type, fits it on the rows x outputs y and calls the method's
    per-output form (`<method>_outputs`), returning the failures (the parts' count and shapes; a one-output fit gives
    one part, the whole). tests/conformance.rs reports them."""
    by_name = {e["name"]: e for e in estimators}
    out = ["", "/// The per-output cut of a split method (split_by_attribute, lane adapter-split-key), replayed through",
           "/// the generated types: the failures, each in words.", "pub fn split_cases() -> Vec<String> {",
           "    #[allow(unused_mut)]", "    let mut failures: Vec<String> = Vec::new();"]
    for c in conformance.get("split_outputs") or []:
        e = by_name.get(c["estimator"])
        found = None
        if e is not None:
            for m, kind, detail in e.get("rust_methods", []):
                ins = {i["name"]: i for i in m["inputs"]}
                if (m["name"] == c["method"]
                        and rust_split_offered(m, kind, detail, "X" in ins and ins["X"].get("optional"))):
                    found = (m, detail)
        if found is None:
            out.append("    // LEFT: %s.%s: no Rust per-output form" % (c["estimator"], c["method"]))
            continue
        m, detail = found
        nested = c.get("nested")
        if nested is not None and nested["estimator"] not in by_name:
            out.append("    // LEFT: %s.%s: its nested base %s is not offered in Rust" % (
                c["estimator"], c["method"], nested["estimator"]))
            continue
        # lane fault-arms (2026-12-09): a META's case is made from its nested base (split_cases "nested"): the base
        # built first, handed to the builder by reference (the core clones it), dropped after the build
        make = ["            let mut m = mojolearn::%s::builder().build()?;" % e["name"]]
        if nested is not None:
            make = ["            let base = mojolearn::%s::builder().build()?;" % nested["estimator"],
                    "            let mut m = mojolearn::%s::builder().%s(&base).build()?;" % (
                        e["name"], rust_ident(nested["param"], "param %s" % nested["param"])),
                    "            drop(base);"]
        fn = rust_ident(m["public"], "method %s" % m["public"]) + "_outputs"
        rows, cols, t = int(c["rows"]), int(c["cols"]), int(c["outputs"])
        what = rust_str("%s.%s" % (c["estimator"], c["method"]))
        first = [c["y"][i * t] for i in range(rows)]
        out += ["    {",
                "        let what = %s;" % what,
                "        let x: Vec<f64> = vec![%s];" % ", ".join(repr(float(v)) for v in c["x"]),
                "        let y: Vec<f64> = vec![%s];" % ", ".join(repr(float(v)) for v in c["y"]),
                "        let first: Vec<f64> = vec![%s];" % ", ".join(repr(float(v)) for v in first),
                "        let counts: [usize; %d] = [%s];" % (len(c["counts"]), ", ".join(
                    str(int(k)) for k in c["counts"])),
                "        let run = || -> mojolearn::Result<Vec<String>> {",
                "            let mut bad = Vec::new();",
                "            let xv = mojolearn::MatrixView::new(&x, %d, %d)?;" % (rows, cols)] + make + [
                "            m.fit(xv, mojolearn::MatrixView::new(&y, %d, %d)?)?;" % (rows, t),
                "            let parts = m.%s(xv)?;" % fn,
                # (the SPLIT rule: the one-array form refuses a fit of several outputs, naming this method)
                "            if m.%s(xv).is_ok() {" % fn[:-len("_outputs")],
                "                bad.push(format!(\"{what}: the one-array form answered a fit of several outputs\"));",
                "            }",
                "            if parts.len() != counts.len() {",
                "                bad.push(format!(\"{what}: {} parts, want {}\", parts.len(), counts.len()));",
                "            }",
                "            for (j, p) in parts.parts().iter().enumerate() {",
                "                if p.rows() != %d || Some(&p.cols()) != counts.get(j) {" % rows,
                "                    bad.push(format!(\"{what}: part {j} is {} x {}\", p.rows(), p.cols()));",
                "                }",
                "            }"]
        if c.get("whole", True):
            out += ["            let mut one = mojolearn::%s::builder().build()?;" % e["name"],
                    "            one.fit(xv, &first[..])?;",
                    "            let whole = one.%s(xv)?;" % fn,
                    "            if whole.len() != 1 || whole.whole().rows() != %d || whole.whole().cols() != counts[0] {"
                    % rows,
                    "                bad.push(format!(\"{what}: one output gives {} parts\", whole.len()));",
                    "            }"]
        else:
            out += ["            let _ = &first;  // (a META fits a 2-D label matrix only: no one-output answer)"]
        out += ["            Ok(bad)",
                "        };",
                "        match run() {",
                "            Ok(bad) => failures.extend(bad),",
                "            Err(e) => failures.push(format!(\"{what}: {e}\")),",
                "        }",
                "    }"]
    out += ["    failures", "}"]
    return out


def render(manifest, conformance, function_conformance=None):
    """The five files. `function_conformance` is capi/tests/function_conformance.json, handed over by
    tools/ops/gen_adapters.py (lane P3-W1B: the function cases travel inline in it; this template reads no file of
    its own for them). The manifest is read once (plan.build_plans); everything below renders plans."""
    plans = plan.build_plans(manifest, conformance, function_conformance)
    return {SYS_OUT: sys_text(plans["words"]),
            EST_OUT: estimators_text(plans),
            FN_OUT: functions_text(plans),
            CONST_OUT: constants_text(plans),
            CASES_OUT: cases_text(plans["conformance"], plans, plans["function_conformance"])}
