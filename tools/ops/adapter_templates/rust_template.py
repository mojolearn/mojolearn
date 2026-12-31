# SPDX-License-Identifier: Apache-2.0
"""THE RUST TEMPLATE (tools/ops/gen_adapters.py --lang rust; lane A-RUST, 2026-12-06).

Writes, from capi/mojolearn_api.json and the member and function conformance of capi/tests/conformance.cases (what
gen_adapters.py passes: `render(manifest, conformance, function_conformance=)`, the function cases INLINE, lane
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
(no case data is generated; 2026-12-14: the conformance runner tests/conformance.rs and its registry are deleted, the
Rust adapter's test is its forms test over the stub library: tests/stub_forms.rs and the generated
tests/stub_forms_typed.rs, FORMS_OUT.)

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
method plans. The helpers a test hands a manifest (estimators_text, functions_text, method_kind) plan it
first.
"""
import re
from pathlib import Path

from adapter_templates import plan
from adapter_templates import forms_expect
from adapter_templates import cross_language
from adapter_templates import views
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

GENERATED = "GENERATED by tools/ops/gen_adapters.py --lang rust (tools/ops/adapter_templates/rust_template.py); do not edit."


class TemplateError(ValueError):
    """An item the Rust template cannot express (rule zero: refused in words, never dropped)."""


class NameClash(RuntimeError):
    """A core name meets a runtime helper's name (RUNTIME_HELPERS, MODEL_FILE_HELPERS, BUILDER_HELPERS): generation
    FAILS, naming both sides (orchestrator's decision, audit left-rust, 2026-12-10). Never a silent rename, never a
    LEFT line: the runtime helper is renamed (it is the adapter's own word), the core keeps its name. Not a
    TemplateError, so no caller turns it into a LEFT line."""


# ---- Rust's words ----------------------------------------------------------------------------------------------

# Rust's strict and reserved keywords: the one table of them is names.RESERVED["rust"] (lane adapter-names)
KEYWORDS = name_rule.RESERVED["rust"]


def variant_name(name, suffix):
    """A method's companion name (`<name>_with`, `<name>_outputs`): a keyword's rename suffix `_` is dropped first, so
    `match_` gives `match_with` (lane w17-core: cpc1-0092 rust.log, clippy non_snake_case on `match__with`)."""
    base = name[:-1] if name.endswith("_") and name[:-1] in KEYWORDS else name
    return base + suffix

#: the names the runtime exports at the crate root (src/lib.rs): an estimator struct may not take one
RUNTIME_NAMES = {"ArrayData", "ArrayElement", "DateTimes", "PACKAGE_VERSION", "SCHEMA_HASH",
                 # lane w682b: an array the core writes (runtime.rs ArrayMut)
                 "ArrayRef", "ArrayMut", "Attribute", "Column", "ConstValue", "Device", "Dict", "Element", "Error",
                 "ErrorKind", "Estimator", "FunctionOutput", "Labels", "Layout", "Matrix", "MatrixView",
                 "MatrixViewMut", "MethodInfo", "Mode", "NdArray", "Nested", "Options", "Output", "Outputs",
                 "PackedText", "ParamValue", "Params", "Result", "SavedState", "SparseIndex", "SparseMatrix",
                 "SparseOutput", "SessionAnswer", "SessionArg", "SessionBuilder", "SessionEstimator", "SessionTensor",
                 "StateRef", "Target", "TextLabels", "Value", "Vendor", "View", "Warning", "WarningCategory",
                 # lane forms-a (wave 4): the float32 buffer shared with the core (lane thin6-g1: Item deleted)
                 "SharedF32",
                 # lane thin8-g1: a described method input of any element type, bfloat16 elements
                 "Bf16", "Described",
                 # lane thin9-g1: a dict value with text values
                 "DictValue",
                 # lane forms-c: THE TABLE X (runtime.rs; exported at the crate root by src/lib.rs)
                 "Table", "TableColumn", "CodeElement",
                 # lane w687 (L4): the DLPack owner and a RESULT's device field (runtime.rs, src/lib.rs)
                 "DlpackTensor", "DeviceOutput"}
#: THE NAMES RULE OF A GENERATED STRUCT (orchestrator's decision, audit left-rust, 2026-12-10), stated once here and in
#: the generated file's header (HEADER_NAMING):
#: 1. a generated member keeps the CORE's name (a method its public name, an attribute its name, a named constructor
#:    its method name), lower case through the one name rule;
#: 2. the runtime's own members (RUNTIME_HELPERS, written by runtime.rs `estimator_type!` / `estimator_members!`;
#:    MODEL_FILE_HELPERS, `model_file_members!`; BUILDER_HELPERS, the builder's) are named so that no core name meets
#:    them; a core name that does FAILS generation (NameClash, both sides named): rename the runtime helper, never
#:    the core's member;
#: 3. two core names of one class that give one Rust name (a method whose Python name is another method's core name,
#:    Conv2d's forward_tensor beside forward; a method and an attribute of one name) are told apart by the CORE name
#:    (the method whose Python name is another's core name takes its own core name, method_wanted), else the later
#:    one in the manifest's order takes the rename suffix `_` (Names.take `core`), its doc saying so (fallback_doc);
#: 4. the words Rust itself gives every type and the runtime cannot rename (LANGUAGE_WORDS: Clone's `clone`) take the
#:    rename suffix `_` as in 3.
#: the members every generated estimator struct has from the runtime (estimator_type!, estimator_members!)
RUNTIME_HELPERS = {"builder", "digest", "warnings", "as_estimator", "as_estimator_mut", "into_estimator", "release",
                   "kernel_devices", "kernel_modes", "to_saved_state", "restore_state", "training_digest",
                   "runtime_numeric_mode", "runtime_vendor", "clone_unfitted",
                   # W2-GEN T-CR (ABI 11): the model-file words of each struct
                   "MODEL_FORMAT", "HAS_MODEL_FILE"}
#: the model file's members (runtime.rs `model_file_members!`): a struct has them only when the core's model file serves
#: its class (manifest "model_file" not false), so only such a struct holds them (lane left-rust)
MODEL_FILE_HELPERS = {"save_bytes", "save_to", "load_bytes", "load_from"}
#: the methods every builder has (estimator_type!)
BUILDER_HELPERS = {"set", "build"}
#: rule 4: Rust's own word on every type (Clone::clone); not the runtime's to rename. (Deleted, audit left-rust:
#: "attribute_shape" and "result", reserved by W1C-GEN, which no struct member is named.)
LANGUAGE_WORDS = {"clone"}


def struct_helpers(e):
    """The runtime helpers one estimator's struct holds before its manifest members (rule 2: RUNTIME_HELPERS; the model
    file's members only where model_file_members! is written, estimator_rs)."""
    return set(RUNTIME_HELPERS) | (set() if e.get("model_file") is False else MODEL_FILE_HELPERS)


#: the docs the generated estimators file opens with: the names rule above, in the user's words
HEADER_NAMING = [
    "//! NAMES: a generated member keeps the core's name (Python's method, attribute or constructor name, in lower",
    "//! case). The runtime's own members (`release`, `runtime_vendor`, `runtime_numeric_mode`, `to_saved_state`,",
    "//! `restore_state`, `kernel_devices`, `kernel_modes`, `save_bytes`, `load_bytes`, ...) are named so that no core",
    "//! name meets them. Two core names of one class that give one Rust name are told apart by the core name (Conv2d's",
    "//! `forward_tensor`, Python's second `forward`), else the later one takes a trailing `_`, as does a core name that",
    "//! is Rust's own `clone`; its doc says so."]


#: every emitted struct's Names (estimator_rs fills it): a named constructor (`impl <Class>` of estimators_text) takes
#: a name none of its class's members has, since two inherent impls of one type may not define one name twice
STRUCT_NAMES = {}
# (SPLIT_NAMES, the list-form methods' names for the conformance runner's registry, went 2026-12-14 with registry_rs)

#: Python's protocol methods (the manifest's "protocol") in Rust's idiom: __len__ -> len (and is_empty, which clippy
#: asks beside a len), __iter__ -> items, __getitem__ -> get, __call__ -> call (W2-GEN T-CR)
PROTOCOL = {"len": "len", "iter": "items", "getitem": "get", "call": "call",
            # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit) as Rust's `set` naming (no
            # IndexMut over a core-held value): a named method, its keywords through the options
            "setitem": "set_item"}
#: the methods every function call builder has
CALL_RESERVED = {"keyword", "call"}
#: lane w664a: (class, core method) -> (its Rust name, its kind), as method_rs named it (read by `sequence_rs`)
METHOD_IDENTS = {}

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
                 "mojolearn_verify_run", "mojolearn_verify_coverage", "mojolearn_verify_find",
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


def rust_type(core, where):
    """An estimator's struct name (lane left-rust, 2026-12-10): the Python class name as it is (type_ident); a core
    name that is not a Rust type name (the core's make_scorer) is its CamelCase (MakeScorer), as Go's type_name serves
    it, its doc giving the core name. TemplateError when even that is no type name."""
    try:
        return type_ident(core, where)
    except TemplateError:
        return camel(core, where)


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


def doc_attr(lines):
    """The `///` doc lines `lines` as ONE `#[doc = "..."]` attribute (lane thin6-g1, decided item 7: a row's doc on the
    row's own line): each line's text after `///`, joined by newlines, which rustdoc reads as the same doc comment."""
    texts = []
    for line in lines:
        s = line.strip()
        if not s.startswith("///"):
            raise TemplateError("doc_attr: %r is no doc line" % line)
        texts.append(s[3:])
    return "#[doc = %s]" % rust_str("\n".join(texts))


#: a generated member's signature and one-call body (fold_members)
_MEMBER_SIG = re.compile(r"^    pub fn (\w+)(?:<(.*?)>)?\((&self|&mut self)(?:, (.*))?\) -> Result<(.*)> \{$")
_MEMBER_BODY = re.compile(r"^        self\.inner\.(\w+)\((.*)\)$")
_MEMBER_ARG = re.compile(r"^(\w+): (.+)$")


def _top_split(text):
    """`text` split at its top-level commas (none inside <>, (), [] or a string)."""
    parts, depth, cur, quoted = [], 0, [], False
    for i, ch in enumerate(text):
        if quoted:
            cur.append(ch)
            if ch == '"' and text[i - 1] != "\\":
                quoted = False
            continue
        if ch == '"':
            quoted = True
        elif ch in "<([":
            depth += 1
        elif ch in ">)]" and not (ch == ">" and i and text[i - 1] == "-"):
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _one_call(args):
    """True when `args` (the text between `self.inner.<fn>(` and the body's last `)`) is that ONE call's arguments: no
    parenthesis closes the call early, so no `.map(...)` / `?` tail follows it (lane rust-offered, brief (e): a
    `members!` row is one call; `self.inner.f(x).map(g)` matched the body pattern with the arguments `x).map(g`)."""
    depth, quoted = 0, False
    for i, ch in enumerate(args):
        if quoted:
            if ch == '"' and args[i - 1] != "\\":
                quoted = False
            continue
        if ch == '"':
            quoted = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _member_row(docs, sig, body):
    """The `members!` row of one member (doc lines, signature line, body line), or None when it is not one call of
    the generic Estimator with plain `name: Type` arguments (that member keeps its whole form)."""
    s, b = _MEMBER_SIG.match(sig), _MEMBER_BODY.match(body)
    if s is None or b is None or not _one_call(b.group(2)):
        return None
    name, gen, recv, args, ret = s.groups()
    arg_list = _top_split(args) if args else []
    if any(_MEMBER_ARG.match(a) is None or a.startswith("self") for a in arg_list):
        return None
    return "        %s%s %s%s(%s) -> %s = %s(%s);" % (
        (doc_attr(docs) + " ") if docs else "", "ro" if recv == "&self" else "rw", name,
        "[%s]" % gen if gen else "", ", ".join(arg_list), ret, b.group(1), b.group(2))


def fold_members(lines):
    """THE ONE-CALL MEMBERS (lane thin6-g1, decided item 7; runtime.rs `members!`): every generated member of an
    estimator's `impl` whose body is one call of the generic Estimator (doc lines, `pub fn` signature, the call, `}`,
    a blank) becomes ONE row of a `crate::runtime::members!` block (consecutive rows share a block): the same public
    API and rustdoc in a fifth of the lines. Every other line passes as it is."""
    out, rows, i = [], [], 0

    def flush():
        if rows:
            out.extend(["    crate::runtime::members! {"] + rows + ["    }", ""])
            del rows[:]

    while i < len(lines):
        j = i
        while j < len(lines) and lines[j].startswith("    ///"):
            j += 1
        if j + 2 < len(lines) and lines[j + 2] == "    }":
            row = _member_row(lines[i:j], lines[j], lines[j + 1])
            if row is not None:
                rows.append(row)
                i = j + 3
                if i < len(lines) and lines[i] == "":
                    i += 1
                continue
        flush()
        out.extend(lines[i:j + 1] if j > i else lines[i:i + 1])
        i = (j + 1) if j > i else (i + 1)
    flush()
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
#: the complex output dtypes: no Element type (an NdArray of the core's dtype, method_kind detail "any")
COMPLEX = {"C64", "C128"}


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


# (Deleted, lane mlb-fix: `label_sets`, this template's own reading of the manifest's "python_ragged" (5 lines). The
# plan says it: `label_sets` true and one variadic array "y", no inputs (plan.method_plan); method_kind and
# method_rs_lines read it.)


# lane thin8-g1 (core8 / capi-root2 FOR THE LANGUAGE LANES): an estimator's check(X, *, method=None) is ITS OWN admit
# method now (CausalLM / the retired layer-placed causal LM class / Sequential: mojolearn_member_call_named routes it to the core check of the
# state), so Rust offers it on the type; the top-level check(estimator, X) function stays
RUST_RULES = dict(plan.OFFER_RULES, check_is_function=False)


def method_kind(m):
    """(kind, detail, None) for a method the Rust adapter offers, or (None, None, reason) (lane A3-RUST: every form the
    header serves; what it leaves out names the header's missing word). kind: fit, partial, fit_rows, fit_result, rows,
    rows_y, scalar, result, names, self (lane rust-offered: a method that is no fit answering the estimator); detail:
    the rows' element type, "labels", or "any" (lane rust-offered: a complex output, an NdArray of the core's dtype).
    W2-GEN T-CR (ABI 11): offer.call_form decides the RESULT form (several outputs, data-sized, X-less or keyword-sized rows: every output kept in the RESULT)
    and the NAMES form; exog / lengths / classes (offer.KEYWORD_INPUTS) travel by name in `Options`."""
    if m.get("c_pending"):
        return None, None, "C path: %s" % m["c_pending"]
    m = _method_of(m)
    if m["call_form"] == "admit":
        # lane wire-gen (C59): Estimator::call_admit (the array block, a dst per tensor / int / state output, a RESULT)
        reason = plan.method_left_reason(m, RUST_RULES)
        return (None, None, reason) if reason else ("admit", None, None)
    if m["label_sets"]:
        # lane mlb-fix: THE LABEL SETS (plan `label_sets`: no X, one variadic array "y"): Estimator::call_label_sets
        # (method_rs_lines), whatever the output form; a plain fit keeps the kind "fit"
        return ("fit" if m["op"] == "FIT" and m.get("fit_output") is None else "label_sets"), None, None
    form = m["output"]["form"]
    names = [i["name"] for i in m["inputs"]]
    other = [n for n in names if n not in RUST_INPUTS and not any(i["name"] == n and i.get("scalar")
                                                                  for i in m["inputs"])]
    if other:
        return None, None, "takes %s: the Rust runtime has no form for it in this pass" % ", ".join(other)
    x = x_input(m)
    # (lane rust-offered: a rank-1 X, ProphetForecaster's fit(ds [o]) / predict(ds [m]), is a View of one column (a
    # slice, DateTimes: rows x 1, what the core takes for a vector X); it was refused "the header passes a matrix")
    # (audit of lane rust-offered: a rank-0 X "[]" counts no comma either; it stays refused, no View is one value)
    if x is not None and x["shape"] and (x["shape"] == "[]" or x["shape"].count(",") not in (0, 1, 2)):
        return None, None, "takes X of shape %s: the header passes a vector, a matrix or a rank-3 batch" % x["shape"]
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
        # lane rust-offered: a method that is no fit answering the estimator itself (Sequential's layer verbs and
        # compile, load_state_dict, to, sync_state, add_seasonality: Python returns self) is ONE call_named whose
        # RESULT is freed, the state changed in place (Estimator::call_self; Julia's `:self` form). Was LEFT: "returns
        # the estimator from operation TRANSFORM: the header has no such call" (134 methods)
        return "self", None, None
    if form == "rows":
        out = output_type(m)
        if out is None and m["output"].get("dtype") in COMPLEX and m["op"] != "FIT" and "y" not in names:
            # lane rust-offered: a complex output (RealSHT.__call__'s C64): an NdArray carrying the dtype the core
            # answers (Estimator::call_rows_any; NdArray::complex64 / complex128 read its pairs), as C++'s AnyArray
            return "rows", "any", None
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


def container_type(a):
    """The Rust type of an attribute the core answers nested (lane adapters-thin, K4: plan attribute "nested", any
    container in plan.CORE_CONTAINERS, records / named / ragged / rows_tuple included: ONE mojolearn_estimator_result read by the one nested reader, `FunctionOutput`), the keyed
    state map ("keyed_states": SurvivalX's fitters_ by causes_), or None."""
    if a.get("keyed_states"):
        # lane adopt-rust-mojo (B1): the keys are the core's texts ("@names" of mojolearn_estimator_present's
        # NAMED_STATES: a text as given, a whole number its digits, any other Python's repr); was String / f64 by the
        # manifest's item type, read by a second call
        return "Vec<(String, Estimator)>"
    if a.get("nested") and not a.get("state"):
        return "FunctionOutput"
    return None


def container_body(a, attributes=()):
    """The body lines of a nested attribute's accessor (container_type's form): the core's one read. Nothing computed;
    a keyed state map is ONE mojolearn_estimator_present (lane adopt-rust-mojo B1: the states by their keys' texts;
    deleted: the keys' read, the states' read and `dict_of` pairing them here, and `keyed_key`)."""
    name = c_lit(a["name"])
    if a.get("keyed_states"):
        return ["        self.inner.present_named(%s)" % name]
    return ["        self.inner.attribute_nested(%s)" % name]


def output_container(o):
    """(Rust type, body tail reading `outputs_`) of an admit method's one data output the core answers NESTED, read by
    the one nested reader by its name: a list output (plan output "nested") or, lane thin5-core D3 (plan.method_plan), a
    METHOD output's tuple / list (Session.shape, learning_rates: fields "<output>.<i>", the output a TUPLE / LIST in
    "@nesting"); or None. (Deleted, lane thin6-g1: the Vec<i64> / Vec<f64> wrap of the old plain field, output_wholes /
    output_reals.)"""
    # (the method plan marks a container output "nested"; thin6-core: plan.output_container answers None, call deleted)
    if o.get("nested") or plan.output_plan(o)["nested"]:
        return "Option<FunctionOutput>", "Ok(outputs_.take(%s))" % rust_str(o["name"])
    return None


def attribute_type(a):
    """(Rust return type, runtime accessor) of a fitted attribute, or None (with the reason) when not offered."""
    answer = a["answer"]
    if answer == "class_value":
        return ("&'static str", "class_value"), None  # lane adapt2: the class's constant
    if answer == "param":
        return ("ParamValue", "param"), None  # lane adapt2: the construction value (get_param)
    # (Deleted, lane adopt-rust-mojo: the `answer == "dict_keys"` row and attribute_rs' "dict" body, with the runtime's
    # attribute_dict: plan.attribute_answer answers no "dict_keys" since lane thin7-core (the dict is the core's
    # "mapping" container, read nested: container_type), so both were unreachable.)
    if answer == "none_sentinel":
        return ("Option<Vec<Option<i64>>>", "sentinel"), None  # lane adapt2: lack-b2 W9
    if a.get("c_pending"):
        return None, "C path: %s" % a["c_pending"]
    contained = container_type(a)
    if contained is not None:
        return (contained, "container"), None  # lane forms-a (plan.container_of): attribute_rs writes the read
    if a.get("result"):
        # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name); lane
        # rust-offered: read in the form the core gives it ("@form": a value, one state, states, named states), the
        # runtime's one RESULT reader (Estimator::attr_result). Was LEFT: "no Rust reader of its fields here yet" (42)
        return ("AttributeResult", "attr_result"), None
    if a.get("none"):
        # ABI 11 (W2-GEN T-CR): always Python's None: no C read
        return ("Value", "none"), None
    if a.get("self"):
        # misc-b W5: Python's attribute is the estimator itself
        return ("&Self", "self"), None
    if a.get("ragged_lengths"):
        # lm1 G5: a list of byte strings the core splits by its lengths block and serves as a LIST attribute; lane
        # rust-offered: read item by item as stored (Estimator::attribute_byte_items, as the Mojo API's
        # attribute_item_bytes and Python's _RaggedAttribute). Was LEFT: "a lengths block the manifest names no reader of"
        return ("Vec<Vec<u8>>", "attribute_byte_items"), None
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
    if a["optional_number"]:
        # lane w698c (plan.optional_number): one number that may be Python's None
        if a["optional_number"] == "int":
            return ("Option<i64>", "attribute_optional_number"), None
        return ("Option<f64>", "attribute_optional_number"), None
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
    if e.get("c_pending") or not e.get("routed", True):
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
            rs_name = rust_type(e["name"], "estimator %s" % e["name"])  # (lane left-rust: make_scorer is MakeScorer)
        except TemplateError as why:
            left.append((e["name"], None, "Rust: %s" % why))
            continue
        if rs_name in RUNTIME_NAMES or (rs_name + "Builder") in RUNTIME_NAMES:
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
    if v == "list" and p.get("items") in RUST_LISTS:
        # (2026-12-17) a list by its items (plan.list_items): every list was &[f64], so a tokenizer's texts or
        # decode_batch's id lists could not be given through their setter
        return RUST_LISTS[p["items"]]
    if v in ("tuple", "list"):
        return ("&[f64]", "Value::Numbers(%(v)s.to_vec())")
    return ("impl Into<Value>", "%(v)s.into()")


#: (2026-12-17) a list param by its items (plan.list_items) -> (Rust argument type, its Value); "number" stays &[f64]
RUST_LISTS = {
    "text": ("&[&str]", "Value::texts(%(v)s)"),
    "integer_lists": ("&[&[i64]]", "Value::List(%(v)s.iter().map(|r| Value::List(r.iter().map(|&x| Value::Int(x))"
                                   ".collect())).collect())"),
    "any": ("impl Into<Value>", "%(v)s.into()"),
}


# ---- estimators.rs ---------------------------------------------------------------------------------------------

def output_doc(m):
    o = m["output"]
    if o["form"] == "self" and m.get("op") not in ("FIT", "PARTIAL_FIT"):
        return "the estimator itself, changed in place (Python returns `self`)"  # lane rust-offered (call_self)
    if o["form"] == "self":
        return "the estimator, fitted in place"
    if o["form"] == "scalar":
        return "one number"
    if o["form"] == "result" and m.get("pairs"):
        # thin4-g1 (THE PAIRS FORM): a splitter's split / split_window answers its (train, test) splits
        return "its (train, test) splits, each a pair of int64 row-index arrays, in Python's order"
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
        out.append("%s/// - `%s` (%s%s, default `%s`): %s" % (indent, q["name"], q["value"],
                                                           RUST_LIST_HELP.get(q.get("items"), ""), default_shown(q),
                                                           md_text(q["doc"])))
    return out


#: (2026-12-17) how a list keyword is given, by its items (plan.list_items), in the method's keyword list
RUST_LIST_HELP = {"number": ": `Value::Numbers` (a whole-number list takes each whole double as that integer)",
                  "text": ": `Value::texts`",
                  "integer_lists": ": `Value::List` of `Value::List` of `Value::Int` (one TREE)",
                  "any": ": any `Value` (`Value::List`, `Value::Tuple`, `Value::integers`, ...)"}


class Names:
    """The identifiers of one Rust scope: a second use of a name is refused in words."""

    def __init__(self, where, reserved=(), helpers=()):
        """`reserved`: names taken in the scope (rule 4's LANGUAGE_WORDS, or another impl's members); `helpers`: the
        runtime's own members in the scope (rule 2): a core name meeting one fails generation (NameClash)."""
        self.where = where
        self.helpers = set(helpers)
        self.used = set(reserved) | self.helpers

    def take(self, name, what, python=None, core=None):
        """`python`: the Python name `name` was made from by lower-casing it. NAMING RULE (the orchestrator's kpss_test
        rule, made one rule for every Rust scope by lane FIX-TEMPLATES): two Python names that differ only in letter
        case give one Rust name; the one with capitals takes the suffix `_upper` (d, d_upper).
        A name that is one of the scope's runtime helpers FAILS generation (NameClash, both sides named; rule 2 of the
        names rule above RUNTIME_HELPERS: the helper is renamed, the core keeps its name).
        `core`: the core name of a method, accessor or constructor. Rule 3 (lane left-rust; audit left-rust): such a
        name taken by another core name of the class (Conv2d's forward_tensor is Python's `forward`, beside `forward`)
        or by a LANGUAGE_WORDS word takes its CORE name when that differs and is free (forward_tensor), else the rename
        suffix `_` (names.RENAME_SUFFIX, as a keyword's), `fallback_doc` giving its doc line. Any other collision is
        refused in words (the caller leaves the item out with a LEFT line where it can)."""
        if name in self.used and python is not None and python != python.lower():
            name += "_upper"
        if name in self.helpers:
            raise NameClash("%s: %s (core name %s) gives the Rust name %s, which is the runtime's own member %s "
                            "(rust/mojolearn/src/runtime.rs): rename the runtime's member, the core keeps its name "
                            "(rust_template RUNTIME_HELPERS)" % (self.where, what, core or python or name, name, name))
        if name in self.used and core is not None:
            for alt in (rust_ident(core, self.where), name + "_"):
                if alt not in self.used:
                    name = alt
                    break
        if name in self.used:
            raise TemplateError("%s: %s gives the Rust name %s, which is taken (the naming rule refuses a collision)"
                                % (self.where, what, name))
        self.used.add(name)
        record(self.where, what, python, name)
        return name


def method_wanted(e, m, where):
    """The Rust name a method asks for: its public name's, except when that public name is ANOTHER method's core name
    in the class (Conv2d's forward_tensor is Python's `forward`, beside the method `forward`): then its core name, in
    whatever order the manifest lists them (lane left-rust; the same rule as plan.py's `public_taken` of lane
    left-cpp, read here from the class's methods so this template needs no plan key)."""
    public = str(m["public"])
    if public != m["name"] and any(x.get("name") == public for x in e.get("methods") or []):
        return rust_ident(m["name"], where)
    return rust_ident(public, where)


def fallback_doc(public, wanted, name, pad="    "):
    """The doc lines of a definition rule 3 / 4 of the names rule (above RUNTIME_HELPERS; Names.take with `core`)
    named: `wanted` (the Rust name of Python's `public`) is another core member's of this type, or Rust's own word, so
    it is `name`. [] when it kept its name."""
    if name == wanted:
        return []
    return ["%s///" % pad, "%s/// Python's `%s`: the Rust name `%s` is another member's of this type (the crate's "
            "names rule), so this is `%s`." % (pad, public, wanted, name)]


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
#: (lane left-rust: core name -> its struct name, rust_type)
OFFERED_TYPES = {}
#: audit w632a: the estimator_type! structs estimators_text WROTE (core name -> struct name): the classes a function
#: answering ONE new state returns as their struct (function_rs); any other class's state is the generic Estimator
STATE_TYPES = {}
#: (lane w658) the methods estimator_rs WROTE per class (core name -> {core method name}; a method LEFT with its reason
#: is not in it), so the cross-language runner (_xl_states_rs) calls only what the struct offers
METHODS_WRITTEN = {}


def admit_rs(e, m, cell, names):
    """An admit method (C59; runtime Estimator::call_admit): the declared arrays as arguments ([`ArrayRef`]; an
    optional one an Option, a variadic list a slice, named arrays (name, array) pairs), every keyword through
    `options` (the core checks them, a required one refused when absent in Python's words); the result typed when the
    method has one output, else [`AdmitResult`]."""
    public = m["public"]
    where = "%s.%s" % (e["name"], m["name"])
    # (lane left-rust; audit left-rust: rule 3 of the names rule, Names.take `core`: HFConfig's __getitem__ beside
    # its own `get` is `getitem`; Session's close is `close`, the runtime's helper being `release`)
    if m.get("protocol") in PROTOCOL:
        wanted = PROTOCOL[m["protocol"]]
        name = names.take(wanted, "method %s" % m["name"], core=m["name"])
    else:
        wanted = method_wanted(e, m, where)
        name = names.take(wanted, "method %s" % public, public, core=m["name"])
    args, build, keys = [], [], "None"
    fixed = []
    variadic = None
    order = []  # lane adapt2: the array block in the DECLARED order ((form, expr)), held arrays and several lists
    named = []  # lane fix-cpp-args: a named block's sources ((form, argument, core name, optional)), declared order
    extra = []  # adapters4 (genfix4 G4-2): (param, arg) of an estimator param whose held arrays the block passes
    holds_arg = None  # lane w667: the argument whose arrays the call adds to the held ones (plan "holds")
    writable = set()  # lane w682b: the arguments the core writes (ArrayMut), each item read as `a.array()`

    def item_of(source, item="a"):
        # one item of a list argument as the call's array: its ArrayRef (an ArrayMut's own, the same pointer)
        return "%s.array()" % item if source in writable else "*%s" % item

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
        # lane w682b: a caller's array the core WRITES (role "inout": an optimizer step's / zero_grad's /
        # grads_to_host's grads, add_param_group's params) is an ArrayMut (made only from a mutable borrow), so a
        # shared slice given there is a compile error; the call passes its ArrayRef (`.array()`, the same pointer).
        # A read-only array keeps its ArrayRef, read as before (`*a`)
        mut = a.get("role") == "inout"
        ty = "ArrayMut" if mut else "ArrayRef"
        if mut:
            writable.add(arg)
        if m.get("arrays_named"):
            # lane fix-cpp-args (2026-12-10): a named block's sources in the declared order: a variadic array is a
            # caller-named list, a declared one ONE array sent under its core name (the conformal X_train / y_train,
            # MoEBlock's router), as Python's block holds them (_dict_of_block). Each was a list argument the body never
            # read: only the LAST array's list was sent (`variadic = ("named", arg)` overwrote it).
            if a.get("variadic"):
                args.append("%s: &[(&str, %s<'_>)]" % (arg, ty))
                named.append(("list", arg, a["name"], False))
            elif a.get("optional"):
                args.append("%s: Option<%s<'_>>" % (arg, ty))
                named.append(("one", arg, a["name"], True))
            else:
                args.append("%s: %s<'_>" % (arg, ty))
                named.append(("one", arg, a["name"], False))
            variadic = ("named", arg)
            continue
        if a.get("variadic"):
            # lane w667 (task O, plan "holds"): arrays the method ADDS to the held ones (add_param_group) are borrowed
            # for the estimator's life ('p, as the construction's), kept in `held` after the call
            args.append("%s: &[%s<'%s>]" % (arg, ty, "p" if a.get("holds") else "_"))
            if a.get("holds"):
                holds_arg = arg
            variadic = ("list", arg)
            order.append(("list", arg))
            continue
        if a.get("optional"):
            args.append("%s: Option<%s<'_>>" % (arg, ty))
            expr = "%s.as_ref().map(ArrayMut::array)" % arg if mut else arg
            build.append(expr)
            order.append(("one", expr))
        else:
            args.append("%s: %s<'_>" % (arg, ty))
            expr = "Some(%s%s)" % (arg, ".array()" if mut else "")
            build.append(expr)
            order.append(("one", expr))
    if m["calls_functions"]:
        # lane w885: what a function's builder calls by `call_in` (runtime.rs FunctionCall::run_in), and (lane w897) an
        # estimator of the session (runtime.rs SessionEstimator): not public
        kinds = ", ".join(rust_str(o.get("kind")) for o in m.get("outputs") or [])
        make = names.take("make", "an estimator of this session")
        call_at = names.take("call_at", "a call by its reference's path")
        make_at = names.take("make_at", "an estimator of this session by its class's name")
        closure = ("        let call = |arrays: &[Option<ArrayRef<'_>>], options: &Options<'_>| self.%s(arrays, options);"
                   % name)
        given = "&self, path: &str, args: impl IntoIterator<Item = A>, options: &Options<'_>"
        # lane w907: the reference's own form, `s.fft.rfft(x, 8)`: Rust has no attribute whose name is read at run time, and
        # a member a function would write every wrapper twice, so the path is a text and the order the reference's
        by_path = ["    /// The function at `path` as its reference writes it, `args` by position and `options` by name:",
                   "    /// `session.call_at(\"fft.rfft\", [SessionArg::from(SessionTensor(x)), Value::from(8).into()], &options)?`",
                   "    /// is `s.fft.rfft(x, 8)`.",
                   "    pub fn %s<'a, A: Into<crate::runtime::SessionArg<'a>>>(%s) -> "
                   "Result<crate::runtime::SessionAnswer> {" % (call_at, given), closure,
                   "        crate::runtime::session_path(&call, path, Vec::new(), args, options)", "    }", "",
                   "    /// The class named `path` made in this session as its reference writes it:",
                   "    /// `session.make_at(\"KMeans\", [Value::from(4)], &Options::new())?` is `s.KMeans(4)`.",
                   "    pub fn %s<'a, A: Into<crate::runtime::SessionArg<'a>>>(%s) -> "
                   "Result<crate::runtime::SessionEstimator<'_>> {" % (make_at, given), closure,
                   "        crate::runtime::SessionEstimator::made_at(std::rc::Rc::new(call), path, args, options)", "    }", ""]
        return by_path + ["    /// The one call this session makes of a function, a class or a class's member of the library.",
                "    pub(crate) fn %s(&self, arrays: &[Option<ArrayRef<'_>>], options: &Options<'_>) -> Result<AdmitResult> {" % (
                    name),
                "        self.inner.call_admit(%s.get()?, arrays, None, &[%s], Some(options))" % (cell, kinds),
                "    }", "",
                "    /// An estimator in this session, from its class's builder: `session.make(PCA::builder().n_components(3))?`",
                "    /// ([`crate::SessionEstimator`]).",
                "    pub fn %s(&self, builder: impl crate::runtime::SessionBuilder) -> "
                "Result<crate::runtime::SessionEstimator<'_>> {" % make,
                "        let call = |arrays: &[Option<ArrayRef<'_>>], options: &Options<'_>| self.%s(arrays, options);" % name,
                "        crate::runtime::SessionEstimator::made(std::rc::Rc::new(call), builder)",
                "    }", ""]
    lines = ["    /// `%s` of the Python class: a typed core admission (its values checked by the core, in Python's" % public,
             "    /// order and words; every keyword through [`Options::keyword`], a list of tensors as",
             "    /// [`Value::Tensors`])."] + fallback_doc(public, wanted, name)
    if variadic and variadic[0] == "named" and len(named) == 1 and named[0][0] == "list":
        body = ["        let keys_: Vec<&str> = %s.iter().map(|(k, _)| *k).collect();" % variadic[1],
                "        let arrays_: Vec<Option<ArrayRef<'_>>> = %s.iter().map(|(_, a)| Some(%s)).collect();" % (
                    variadic[1], item_of(variadic[1]))]
        keys = "Some(&keys_)"
    elif variadic and variadic[0] == "named":
        # (lane fix-cpp-args: the declared arrays under their names, then each list's entries, a key the block
        # already holds skipped: one array per key, the first given, as Python's _dict_of_block)
        body = ["        let mut keys_: Vec<&str> = Vec::new();",
                "        let mut arrays_: Vec<Option<ArrayRef<'_>>> = Vec::new();"]
        for k, (form, arg, core, optional) in enumerate(named):
            if form == "one" and optional:
                body += ["        if let Some(a) = %s {" % (("&%s" % arg) if arg in writable else arg),
                         "            keys_.push(%s);" % rust_str(core),
                         "            arrays_.push(Some(%s));" % ("a.array()" if arg in writable else "a"), "        }"]
            elif form == "one":
                body += ["        keys_.push(%s);" % rust_str(core),
                         "        arrays_.push(Some(%s%s));" % (arg, ".array()" if arg in writable else "")]
            else:
                body.append("        for (k, a) in %s.iter() {" % arg)
                if k:
                    body.append("            if keys_.contains(k) { continue; }")
                body += ["            keys_.push(*k);", "            arrays_.push(Some(%s));" % item_of(arg),
                         "        }"]
        keys = "Some(&keys_)"
    elif len([f for f, _ in order if f == "list"]) > 1 or any(x == "self.held" for _, x in order) or extra:
        # (lane adapt2: the held arrays and the caller's lists, in the declared order)
        body = ["        let mut arrays_: Vec<Option<ArrayRef<'_>>> = Vec::new();"]
        for form, expr in order:
            if form == "list":
                body.append("        arrays_.extend(%s.iter().map(|a| Some(%s)));" % (expr, item_of(expr)))
            else:
                body.append("        arrays_.push(%s);" % expr)
    elif variadic:
        body = ["        let mut arrays_: Vec<Option<ArrayRef<'_>>> = vec![%s];" % ", ".join(build),
                "        arrays_.extend(%s.iter().map(|a| Some(%s)));" % (variadic[1], item_of(variadic[1]))]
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
    sig = ", ".join(["&mut self" if holds_arg else "&self"] + args + ["options: &Options<'_>"])
    if holds_arg and not (not outs or set(kinds) <= {"none", "self"}):
        raise ValueError("Rust template: %s: a method holding arrays (\"holds\") answers nothing" % where)
    if not outs or set(kinds) <= {"none", "self"}:
        # (lane w667: the added arrays held after the core took them, so every later held block passes them)
        # (lane w682b: a "holds" list is the core's to write, an ArrayMut list: its ArrayRefs kept, the same pointers)
        keep = ["        self.held.extend(%s.iter().map(ArrayMut::array));" % holds_arg if holds_arg in writable
                else "        self.held.extend_from_slice(%s);" % holds_arg] if holds_arg else []
        lines += ["    pub fn %s(%s) -> Result<()> {" % (name, sig)] + body + ["        %s?;" % call] + keep + [
            "        Ok(())"]
    elif len(outs) == 1 and kinds[0] in ("tensor", "int"):
        lines += ["    pub fn %s(%s) -> Result<i64> {" % (name, sig)] + body + ["        %s?.word(0)" % call]
    elif len(outs) == 1 and kinds[0] == "scalar":
        lines += ["    pub fn %s(%s) -> Result<f64> {" % (name, sig)] + body + ["        Ok(%s?.value)" % call]
    elif len(outs) == 1 and kinds[0] == "state":
        cls = outs[0].get("kind_name") or ""
        if cls in OFFERED_TYPES:
            lines += ["    pub fn %s(%s) -> Result<%s> {" % (name, sig, OFFERED_TYPES[cls])] + body + [
                "        Ok(%s { inner: %s?.take_state(0)? })" % (OFFERED_TYPES[cls], call)]
        else:
            lines += ["    pub fn %s(%s) -> Result<Estimator> {" % (name, sig)] + body + [
                "        %s?.take_state(0)" % call]
    elif len(outs) == 1 and kinds[0] == "data" and output_container(outs[0]) is not None:
        # the one data output the core answers nested (a list; a method's tuple / list: Session.shape)
        ty, tail = output_container(outs[0])
        lines += ["    pub fn %s(%s) -> Result<%s> {" % (name, sig, ty)] + body + [
            "        let %soutputs_ = %s?.outputs;" % ("mut " if ".take(" in tail else "", call), "        %s" % tail]
    elif kinds and set(kinds) <= {"tensors", "data"}:
        lines += ["    pub fn %s(%s) -> Result<Outputs> {" % (name, sig)] + body + ["        Ok(%s?.outputs)" % call]
    else:
        lines += ["    pub fn %s(%s) -> Result<AdmitResult> {" % (name, sig)] + body + ["        %s" % call]
    lines += ["    }", ""]
    if m["hidden"]:
        # lane adapt2 (nn2b2 W2, plan "hidden"): the adapter's own call (bind_params runs at build): private
        lines = ["    #[allow(dead_code)]"] + [x.replace("    pub fn ", "    fn ", 1) for x in lines]
    return lines


def md_text(text):
    """(2026-12-16) A schema text inside a rustdoc comment, one line: Markdown's backslash, brackets (an intra-doc
    link) and `<` (an HTML tag) escaped, so rustdoc shows the words as written and `cargo doc` warns on none."""
    return (" ".join(str(text).split()).replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
            .replace("<", "\\<"))


def method_forms_doc(m):
    """lane forms-a round 2 (lane wiring-core's method keys, read from the method plan): the doc lines of what the
    caller hands over; the runtime adds nothing. First the method's own text (the schema's method "doc", 2026-12-16)
    and, below it, its outputs' texts (the schema's output "doc"; its keywords' are on the `_with` form,
    `keywords_doc`)."""
    out = ["    /// %s" % md_text(m["doc"])] if m.get("doc") else []
    arrays = [a for a in m.get("arrays") or [] if a.get("doc")]
    if arrays:
        out += ["    ///", "    /// Its arrays (through [`Options::array`]):"]
        out += ["    /// - `%s`: %s" % (a["name"], md_text(a["doc"])) for a in arrays]
    outs = [o for o in m.get("outputs") or [] if o.get("doc")]
    if outs:
        out += ["    ///", "    /// Its outputs:"]
        out += ["    /// - `%s`: %s" % (o["name"], md_text(o["doc"])) for o in outs]
        out.append("    ///")
    # (lane forms-c, plan.TABLE_FORM, method key x_table: the X of rows may be THE TABLE X; lane thin4-g1, D4: said once
    # in the type's doc, no longer on each method)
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


def iterated_rs(e, m):
    """(window method's Rust name, total method's Rust name, its count output, chunk) of a method answered lazily
    (manifest "iterated": {"window", "total", "chunk"}: LeavePOut.split over split_window, as python_template.py's
    generator), or None (no "iterated", or its window / total method not offered in Rust)."""
    it = m.get("iterated")
    if not isinstance(it, dict) or not it.get("window") or not it.get("total"):
        return None
    offered = {x["name"]: x for x, _k, _d in e.get("rust_methods") or []}
    window, total = offered.get(it["window"]), offered.get(it["total"])
    if window is None or total is None:
        return None
    count = ((total.get("outputs") or [{}])[0]).get("name") or total["name"]
    ident = lambda x: rust_ident(str(x["public"]), "%s.%s" % (e["name"], x["public"]))  # noqa: E731
    return ident(window), ident(total), count, int(it.get("chunk") or 1)


def lazy_rs(m, lazy, names):
    """The public method of an iterated answer: a [`Windows`] iterator over the window method's calls (start / count
    as its keywords), its total the total method's count output, read once. Nothing computed here."""
    window, total, count, chunk = lazy
    name = names.take(rust_ident(str(m["public"]), "method %s" % m["name"]), "method %s (lazy)" % m["name"])
    return ["    /// `%s` of the Python class, lazily: an iterator of one window of at most %d splits read from the core"
            % (m["public"], chunk),
            "    /// at a time (`%s`), each item one (train, test) split." % window,
            "    pub fn %s<'a>(&'a self, x: impl Into<View<'a>>) -> Result<Windows<'a>> {" % name,
            "        let x: View<'a> = x.into();",
            "        let total = count_of(&self.%s(Some(x), None)?, %s);" % (total, rust_str(count)),
            "        Ok(Windows::new(Box::new(move |start, count| {",
            "            self.%s(x, &Options::new().keyword(\"start\", start).keyword(\"count\", count))" % (
                variant_name(window, "_with")),
            "        }), total, %d))" % chunk,
            "    }", ""]


def method_rs(e, m, kind, detail, cell, names):
    # lane forms-a round 2: the method keys' doc lines, before the method's own (none before nothing)
    lines = method_rs_lines(e, m, kind, detail, cell, names)
    # lane adapter-names: a method the name rule renames (a keyword: match -> match_) gives its core name in the doc
    # of each of its forms (`match_`, `match_with`, `match_into`, ...); a protocol method keeps Rust's idiom
    public = str(m["public"])
    if lines and m.get("protocol") not in PROTOCOL:
        note = renamed_doc(public, rust_ident(public, "%s.%s" % (e["name"], public)), "    ")
        if note:
            lines = [x for line in lines for x in (note + [line] if line.startswith("    pub fn ") else [line])]
    return (method_forms_doc(m) + lines) if lines else lines


def rust_split_offered(m, kind, detail):
    """Lane adapter-split-key: True when a rows method's per-output form `<method>_outputs(x)` is written (plan
    split_by_attribute on a rows method of an X answering numbers of a fixed element type); the conformance's split
    cases call only such a method. (lane left-rust: an optional X too, RadiusNeighborsClassifier.predict_proba(X=None):
    its companion takes `Option<View>`, as its one-array form; the refusal of it is deleted)"""
    return bool(plan.list_form(m) and kind == "rows" and detail not in ("labels", "any")
                and any(i["name"] == "X" for i in m.get("inputs") or []) and not m.get("output_dtype_from_block"))


def method_rs_lines(e, m, kind, detail, cell, names):
    """The method's forms; a method rule 3 of the names rule renamed (Names.take `core`) carries `fallback_doc`'s line
    in the doc of its first form (lane left-rust)."""
    if kind == "admit":
        return admit_rs(e, m, cell, names)
    renamed = []
    lines = _method_rs_lines(e, m, kind, detail, cell, names, renamed)
    if renamed:
        first = next((i for i, x in enumerate(lines) if x.startswith("    pub fn ")), None)
        if first is not None:
            lines = lines[:first] + renamed + lines[first:]
    return lines


def _method_rs_lines(e, m, kind, detail, cell, names, renamed):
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
    # (lane rust-offered: a method's named array block (Mamba1Block.load_state_dict's weights) travels by name through
    # Options::array, the call's ARRAY BLOCK: such a method has its `_with` form)
    # (the label sets and a ragged X are their own forms, below; an array already named by_name is said there)
    block = [] if m["label_sets"] or m.get("ragged") else [
        a["name"] for a in m.get("arrays") or [] if a["name"] not in by_name]
    keywords = bool(m.get("params")) or bool(by_name) or bool(block)
    where = "%s.%s" % (e["name"], m["name"])
    protocol = m.get("protocol")
    public = m["public"]
    # (lane left-rust: a name another core member took takes rule 3 of the names rule, Names.take `core`, its doc
    # saying so; a runtime helper's name fails generation, NameClash)
    if protocol in PROTOCOL:
        wanted = PROTOCOL[protocol]
        name = names.take(wanted, "method %s (protocol %s)" % (m["name"], protocol), core=m["name"])
    else:
        # W2-GEN T-CR: its public name (offer.public_name: MCMC's fit is Python's `run`)
        wanted = method_wanted(e, m, where)
        name = names.take(wanted, "method %s" % public, public, core=m["name"])
    renamed[:] = fallback_doc(public, wanted, name)
    # (lane w664a: the method's Rust name and kind, for the "sequence_of" members over it, `sequence_rs`)
    METHOD_IDENTS[(e["name"], m["name"])] = (name, kind)
    if kind == "names":
        # ABI 11: get_feature_names_out (op MOJOLEARN_OP_NAMES: the core answers it; input_features texts or None)
        return ["    /// `%s(input_features)` of the Python class: the output feature names (the core answers them)." % public,
                "    pub fn %s(&self, input_features: Option<&[&str]>) -> Result<Vec<String>> {" % name,
                "        self.inner.get_feature_names_out(input_features)",
                "    }",
                ""]
    if m["label_sets"]:
        # lane thin8-g1 (core8, THE LABEL SETS; lane mlb-fix: the plan's `label_sets`): y the samples' label sets, one ArrayRef each, sent as the call's array
        # list named "y" (Estimator::call_label_sets; deleted: the caller's flatten into one y and their counts X)
        fit = m["op"] == "FIT" and not m.get("fit_output")
        # (a fit answers unit through its own runtime method: a `members!` row is one call, with no `.map(...)` tail;
        # compile round 2026-12-10)
        ret, call = ("()", "fit_label_sets") if fit else ("Outputs", "call_label_sets")
        head = ("    /// `%s` of the Python class: y the samples' label sets, one [`ArrayRef`] each (numbers, or a "
                "[`PackedText`]'s texts; the core joins them) -> %s." % (
                    public, "the estimator, fitted in place" if fit else "its named outputs ([`Outputs`])"))
        out = [head, "    pub fn %s(&mut self, y: &[ArrayRef<'_>]) -> Result<%s> {" % (name, ret),
               "        self.inner.%s(%s.get()?, y, None)" % (call, cell), "    }", ""]
        if keywords:
            with_ = names.take(variant_name(name, "_with"), "method %s" % m["name"])
            out += [head, "    ///", "    /// With [`Options`]: the method's keywords."] + keywords_doc(m, "    ") + [
                "    pub fn %s<'a>(&mut self, y: &[ArrayRef<'_>], options: &Options<'a>) -> Result<%s> {" % (with_, ret),
                "        self.inner.%s(%s.get()?, y, Some(options))" % (call, cell), "    }", ""]
        return out
    if kind == "result" and m.get("ragged"):
        # thin4-g1 (after thin3-core row 31, plan "ragged"): a RAGGED X taken as the caller's items (byte strings for a
        # U8 X, token-id sequences for an I64 X), each one entry of the call's array list named "X" (no join, no
        # lengths y here; deleted: `ragged_bytes`, the caller's join into one X and its lengths y)
        u8 = str(m.get("x_dtype") or "").upper() == "U8"
        bound, fn = ("B: AsRef<[u8]>", "call_ragged_bytes") if u8 else ("B: AsRef<[i64]>", "call_ragged_ids")
        what = "byte strings (`&[&str]`, `&[Vec<u8>]`, ...)" if u8 else "token-id sequences (`&[Vec<i64>]`, ...)"
        head = "    /// `%s` of the Python class: X the %s, one item each -> its named outputs ([`Outputs`]: %s)." % (
            public, what, ", ".join("`%s`" % o["name"] for o in m.get("outputs") or []) or "its fields")
        out = [head, "    pub fn %s<%s>(&self, items: &[B]) -> Result<Outputs> {" % (name, bound),
               "        self.inner.%s(%s.get()?, items, None)" % (fn, cell), "    }", ""]
        if keywords:
            with_ = names.take(variant_name(name, "_with"), "method %s" % m["name"])
            out += [head, "    ///", "    /// With [`Options`]: the method's keywords."] + keywords_doc(m, "    ") + [
                "    pub fn %s<'a, %s>(&self, items: &[B], options: &Options<'a>) -> Result<Outputs> {" % (with_, bound),
                "        self.inner.%s(%s.get()?, items, Some(options))" % (fn, cell), "    }", ""]
        return out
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
    if has_y and "y" not in positional:
        raise TemplateError("%s: positional %r does not name every argument the Rust method takes (%s)"
                            % (where, positional, ", ".join(n for n in ("X", "y") if n in ins)))
    if has_x and "X" not in positional:
        # lane left-rust: an X Python takes by keyword only (econml's fit(Y, T, *, X=None): DRLearner, S/T/XLearner)
        # is the argument after the positional ones, as Go's form takes it (go_positional); y first then
        positional = list(positional) + ["X"]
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
    if block:
        head += " Its arrays %s by name through [`Options::array`]." % ", ".join("`%s`" % n for n in block)
    if m.get("nested_answer"):
        # lane adapters-thin (row 10): the core answers the dict of dicts by dotted names, nested by the one reader
        head += " Python's `result[a][b]` is [`Outputs::map`]`(a)?.get(b)`."
    out = []
    # lane adapters-thin (THE LIST FORM, plan `list_form`; Rust's return type is one Matrix): a list-form method keeps
    # its one-array forms (the core refuses their dst call for a fit of several outputs, in its words) and gains
    # `<method>_outputs`, the RESULT call answering one Matrix per output. (Deleted: split_refuse's counts read.)
    sb = plan.list_form(m)
    split = None
    if sb:
        if not rust_split_offered(m, kind, detail):
            raise TemplateError("%s answers a list of outputs (list_form) but has no Rust companion form" % where)
        split = names.take(variant_name(name, "_outputs"), "method %s" % m["name"])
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
        variants.append((names.take(variant_name(name, "_with"), "method %s" % m["name"]), "options"))
    for ident, opts in variants:
        sig = list(args) + (["options: &Options<'a>"] if opts else [])
        opt_expr = "Some(options)" if opts else "None"
        life = "<'a>" if any("'a" in s for s in sig) else ""
        lines = [head]
        if opts:
            # lane thin6-g1 (decided item 7, docs once): the variant names its base form instead of repeating its doc
            lines = ["    /// [`Self::%s`] with [`Options`]: %s." % (name, ", ".join(
                (["the sample weights"] if takes_w else []) + (["the method's keywords"] if m.get("params") else [])
                + ["`%s` by name" % n for n in by_name] + (["its arrays by name"] if block else [])))]
            lines += keywords_doc(m, "    ")
        recv, call_args = "&self", "%s.get()?, %s, %s, %s" % (cell, x_expr, y_expr, opt_expr)
        if kind in ("fit", "partial") and m.get("result_object"):
            # W2-GEN T-CR: the method returns Python's result object (STL fit's DecomposeResult); lane adopt-rust-mojo
            # (B2): the fit's own RESULT carries it (the core reads the fields after the fit, by their Python names),
            # each moved out once (deleted: one attr_stored per field after the fit)
            struct, reads = result_struct_reads(e, m)
            lines.append("    pub fn %s%s(&mut self, %s) -> Result<%s> {" % (ident, life, ", ".join(sig), struct))
            lines.append("        let %s = self.inner.fit_result(%s)?;" % ("mut fields" if reads else "_", call_args))
            lines.append("        Ok(%s { %s })" % (struct, ", ".join("%s: fields.take(%s)" % (f, rust_str(a))
                                                               for f, a in reads)))
        elif kind in ("fit", "partial"):
            lines.append("    pub fn %s%s(&mut self, %s) -> Result<()> {" % (ident, life, ", ".join(sig)))
            lines.append("        self.inner.fit_spec(%s)" % call_args)
        elif kind == "fit_result":
            lines.append("    pub fn %s%s(&mut self, %s) -> Result<Outputs> {" % (ident, life, ", ".join(sig)))
            lines.append("        self.inner.fit_result(%s)" % call_args)
        elif kind == "self":
            # lane rust-offered: a method that is no fit answering the estimator (Python's `self`): one call, the state
            # changed in place, unit as a fit answers it (a `members!` row: one call, no tail)
            lines.append("    pub fn %s%s(&mut self, %s) -> Result<()> {" % (ident, life, ", ".join(sig)))
            lines.append("        self.inner.call_self(%s)" % call_args)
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
            if detail == "any" or (detail != "labels" and m["output_dtype_from_block"]):
                # adapters4 (genfix4 G4-4): the model's own dtype (the core's OUTPUTS answer), never a fixed float32;
                # lane rust-offered: a complex output (detail "any") the same way, its dtype the core's
                ret, fn = "NdArray", "call_rows_any"
            if sb:
                lines.append("    ///")
                lines.append("    /// %s" % plan.split_doc(sb, split, "whole"))
            lines.append("    pub fn %s%s(%s, %s) -> Result<%s> {" % (ident, life, recv, ", ".join(sig), ret))
            # (lane adapters-thin, K2: a list-form method's dst call is refused by the CORE for several outputs, in its
            # words: nothing is read after the call)
            lines.append("        self.inner.%s(%s.get()?, %s, %s)" % (fn, cell, x_expr, opt_expr))
        elif kind == "rows_y":
            lines.append("    pub fn %s%s(%s, %s) -> Result<Matrix<%s>> {" % (ident, life, recv, ", ".join(sig), detail))
            lines.append("        self.inner.call_rows_y(%s)" % call_args)
        elif kind == "result" and m.get("pairs"):
            # thin4-g1 (THE PAIRS FORM, manifest "pairs": every splitter's split and split_window): the core answers
            # the list of (train, test) pairs, moved out by `split_pairs` (nothing cut here; was: Outputs of train /
            # train_ends / test / test_ends)
            lines.append("    pub fn %s%s(%s, %s) -> Result<Vec<(NdArray, NdArray)>> {" % (ident, life, recv,
                                                                                         ", ".join(sig)))
            lines.append("        split_pairs(self.inner.call_result(%s)?)" % call_args)
        elif kind == "result":
            lines.append("    pub fn %s%s(%s, %s) -> Result<Outputs> {" % (ident, life, recv, ", ".join(sig)))
            lines.append("        self.inner.call_result(%s)" % call_args)
        else:  # scalar
            lines.append("    pub fn %s%s(%s, %s) -> Result<f64> {" % (ident, life, recv, ", ".join(sig)))
            lines.append("        self.inner.call_scalar(%s)" % call_args)
        lines = [s.replace("(&self, ) ", "(&self) ").replace("(&mut self, ) ", "(&mut self) ") for s in lines]
        lines.append("    }")
        out += lines + [""]
    if kind == "rows" and detail not in ("labels", "any") and not x_opt:
        # (lane rust-offered: no `_into` of a complex output: a complex element is no `Element`; its NdArray form only)
        into = names.take(name + "_into", "method %s" % m["name"])
        out += ["    /// [`Self::%s`] written into `dst` (rows of X x the output's columns), in its element type and "
                "layout: no allocation." % name]
        if sb:
            out += ["    /// %s" % plan.split_doc(sb, split, "whole")]
        out += ["    pub fn %s<'a, T: Element>(&self, x: impl Into<View<'a>>, dst: MatrixViewMut<'_, T>) -> Result<()> {"
                % into,
                "        self.inner.call_into(%s.get()?, x.into(), dst, None)" % cell,
                "    }", ""]
    if sb:
        # lane adapters-thin (THE LIST FORM, K2): the companion makes the RESULT call; the core cuts the answer into one
        # field per output (or the one field of a one-output fit), each read once as a Matrix (Estimator::call_list)
        x_ty, x_in = (("Option<View<'a>>", "x.unwrap_or_else(View::none)") if x_opt else
                      ("impl Into<View<'a>>", "x.into()"))
        out += [head,
                "    ///",
                "    /// %s" % plan.split_doc(sb, None, "parts"),
                "    pub fn %s<'a>(&self, x: %s) -> Result<Vec<Matrix<%s>>> {" % (split, x_ty, detail),
                "        self.inner.call_list(%s.get()?, %s, None)" % (cell, x_in),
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
    elif (m.get("sparse") or {}).get("output") in ("same", "csr") and kind == "fit_rows" and detail != "labels":
        # lane w481: the fit method's own form of it (fit_transform of a sparse X: Log1pTransformer,
        # TotalCountNormalizer, HighlyVariableGenes): ONE fit call with the fit output, no dst and a RESULT
        # (Estimator::fit_sparse), the estimator fitted in place, the answer the CSR `<method>_sparse` of transform gives
        # (audit w481a: y as the dense form takes it, `y_expr`; was dropped, HighlyVariableGenes' optional y)
        sname = names.take(name + "_sparse", "method %s" % m["name"])
        y_sig = ""
        if has_y:
            y_sig = ", y: Option<Target<'a>>" if y_opt else ", y: impl Into<Target<'a>>"
        out += [head,
                "    ///",
                "    /// For a sparse X: the model fitted on it and the answer in CSR form (`indptr` / `indices` `None`: "
                "X's own structure).",
                "    pub fn %s<'a>(&mut self, x: &SparseMatrix<'_>%s, options: Option<&Options<'_>>) -> "
                "Result<SparseOutput> {" % (sname, y_sig),
                "        self.inner.fit_sparse(%s.get()?, x, %s, options)" % (cell, y_expr),
                "    }", ""]
    if m.get("csr_answer") and kind in ("rows", "fit_rows") and detail != "labels":
        # an answer the model's settings make a CSR matrix (manifest "csr_answer": sparse_output, sparse_threshold,
        # dense_output): the companion that returns it (Estimator::call_csr / fit_csr); the method itself returns a
        # Matrix and refuses a CSR answer in words that name this one
        cname = names.take(name + "_csr", "method %s" % m["name"])
        fits = kind == "fit_rows"
        y_sig = ""
        if fits and has_y:
            y_sig = ", y: Option<Target<'a>>" if y_opt else ", y: impl Into<Target<'a>>"
        out += [head,
                "    ///",
                "    /// When the answer is a sparse matrix, as the model's settings make it: its CSR parts.",
                "    pub fn %s<'a>(%s, x: impl Into<View<'a>>%s, options: Option<&Options<'_>>) -> Result<SparseOutput> {"
                % (cname, "&mut self" if fits else "&self", y_sig),
                ("        self.inner.fit_csr(%s.get()?, x.into(), %s, options)" % (cell, y_expr)) if fits else
                ("        self.inner.call_csr(%s.get()?, x.into(), options)" % cell),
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
    """(the Rust struct name, [(field, attribute, Python name)], [(field, param, Python name)]) of an attribute's
    "compose" ({"class", "fields", "params"}: Python's monitor_ object), the struct named `<Estimator><Class>` at the
    crate root (W2-GEN T-CR). The Python name is the field the core answers it under (lane adopt-rust-mojo B1)."""
    comp = a["compose"] or {"class": None, "fields": [], "params": []}
    where = "%s.%s compose" % (e["name"], a["name"])
    struct = type_ident(str(e["name"]) + str(comp["class"]), where)
    names = Names(struct)
    fields = [(names.take(rust_ident(k, where), "field %s" % k, k), v, k) for k, v in comp["fields"]]
    params = [(names.take(rust_ident(k, where), "field %s" % k, k), v, k) for k, v in comp["params"]]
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
        out += doc("Python's `%s` (`%s.%s`): its fitted fields as presented, its settings as the parameter values "
                   "(get_params' form), each as the core answers the composed object (one read)."
                   % (a["compose"].get("class"), e["name"], a["name"]))
        out += ["#[derive(Clone, Debug, PartialEq)]", "pub struct %s {" % struct]
        for f, attr, _py in fields:
            out += ["    /// The fitted `%s`." % attr, "    pub %s: Option<FunctionOutput>," % f]
        for f, param, _py in params:
            # (lane adopt-rust-mojo B1: the core answers a parameter as get_params writes it; was ParamValue, a
            # get_param read per parameter)
            out += ["    /// The parameter `%s`." % param, "    pub %s: Option<FunctionOutput>," % f]
        out += ["}", ""]
    return out


def attribute_rs(e, a, typed, names):
    ret, call = typed
    # (lane left-rust; audit left-rust: rule 3 of the names rule, Names.take `core`, against another core member of
    # the class; the retired distributed IVF holder's `devices` is `devices`, the runtime's helper being kernel_devices)
    ident = names.take(rust_ident(a["name"], "%s.%s" % (e["name"], a["name"])), "attribute %s" % a["name"], a["name"],
                       core=a["name"])
    served = a.get("as") or a.get("dtype")
    if call == "attr_result":
        # lane rust-offered: a RESULT attribute's form is the core's ("@form"), not the manifest's shape and dtype
        text = doc("%s: in the form the core gives it ([`AttributeResult`]: a value, one fitted estimator, a list of "
                   "them, or them by name; each estimator a new one this caller owns)." % (
                       str(a.get("doc", "")).rstrip(".")), "    ")
    else:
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
        # lane adopt-rust-mojo (B1): the core's ONE text (mojolearn_estimator_present: the U8 bytes as UTF-8, trailing
        # NULs cut); deleted: the bytes read and decoded here
        return text + ["    ///", "    /// %s (the core's text)." % what[0].upper() + what[1:],
                       "    pub fn %s(&self) -> Result<String> {" % ident,
                       "        self.inner.present_text(%s)" % c_lit(a["name"]),
                       "    }", ""]
    if call == "container":
        # lane adapters-thin (K4): Python's tuple / list / CSR record as the core nests it (one read, the one nested
        # reader: FunctionOutput::List / Tuple / Sparse), or the keyed state map (plan "keyed_states")
        what = ("Python's dict keyed by `%s`, as (key, value) pairs in order" % a["keyed_states"]
                if a.get("keyed_states") else
                "Python's %s as the core nests it (a list / tuple of items in their types, one per row, or a sparse "
                "matrix)" % (a.get("container") or "container"))
        return text + ["    ///", "    /// %s." % what, "    pub fn %s(&self) -> Result<%s> {" % (ident, ret)] + \
            container_body(a, e.get("attributes") or []) + ["    }", ""]
    if call == "compose":
        # lane adopt-rust-mojo (B1): ONE mojolearn_estimator_present answers the composed object's fields by their
        # Python names, each moved out once (deleted: one attr_stored per field and one get_param per parameter, 1 + 2k
        # C calls)
        struct, fields, params = compose_struct_fields(e, a)
        reads = ["%s: fields.take(%s)" % (f, rust_str(py)) for f, _src, py in fields + params]
        return text + ["    pub fn %s(&self) -> Result<%s> {" % (ident, struct),
                       "        let %s = self.inner.present_fields(%s)?;" % ("mut fields" if reads else "_", c_lit(a["name"])),
                       "        Ok(%s { %s })" % (struct, ", ".join(reads)),
                       "    }", ""]
    return (text
            + ["    pub fn %s(&self) -> Result<%s> {" % (ident, ret),
               "        self.inner.%s(%s)" % (call, c_lit(a["name"])),
               "    }", ""])


def varargs_rs(e, name, builder, names, plain):
    """lane w664 (the manifest's class-level "varargs", plan `varargs_param`: Sequential's `layers`): the type's
    `with_<param>(&[&a, &b, &c])`, the builder with the list set: `Sequential::with_layers(&[&linear, &relu]).build()?`
    (any setter between). The items are the models' references (`AsRef<Estimator>`, estimator_type!), each read for its
    handle once: the ONE estimator-list value `builder().set("layers", Value::estimators(...))` sends (the same C call).
    They are declarations the core copies at construction: temporaries borrowed for the call are fine. `plain`: the
    plain build (no held, delivered, construct_with or data form). Every other class: no line."""
    vp = e.get("varargs_param")
    if vp is None or not plain:
        return []
    # (recorded as a constructor whose core name is the parameter's: check_adapter_names reads `identifiers`)
    ctor = names.take("with_" + rust_ident(vp["name"], name), "constructor %s (varargs)" % vp["name"])
    # (the forms test's varargs check, forms_typed_rs)
    FORMS["estimators"].setdefault(e["name"], {"type": name, "setters": {}})["varargs"] = (ctor, vp["name"])
    return ["    /// Python's `%s(*%s)`: the %s as one slice of references, `%s::%s(&[&a, &b, &c]).build()?` (any "
            "setter" % (e["name"], vp["name"], vp["name"], name, ctor),
            "    /// between); one list of handles, the value `builder().set(%s, Value::estimators(...))` sends. They are"
            % rust_str(vp["name"]),
            "    /// declarations the core copies at construction: temporaries borrowed for the call are fine.",
            "    pub fn %s(items: &[&dyn AsRef<Estimator>]) -> %s {" % (ctor, builder),
            "        let items_: Vec<crate::runtime::Nested> =",
            "            items.iter().map(|e| crate::runtime::Nested::from(AsRef::<Estimator>::as_ref(*e))).collect();",
            "        %s::builder().set(%s, Value::estimators(&items_))" % (name, rust_str(vp["name"])),
            "    }",
            ""]


def sequence_rs(e, names):
    """lane w664a (the manifest's "sequence_of", plan `sequence_of`: Sequential.layers): Python's len(model) and
    model[i] in Rust's protocol idiom (PROTOCOL: len -> len and is_empty, getitem -> get), over that method's answer:
    the core's list, the RESULT's root, which the one nested reader answers as ONE output named "" (read_fields_in).
    len() counts its items, get(i) moves item i (from 0) out, as the core nested it (a layer's tuple, a
    FunctionOutput). Each is one call of the method, as Python's len(model) is; nothing is counted or built here but
    the slice's length. Two statements each, so fold_members keeps them whole. Every other class: no line."""
    seq = e.get("sequence_of")
    got = METHOD_IDENTS.get((e["name"], seq)) if seq else None
    if got is None or got[1] != "result":
        return []
    if any(m.get("protocol") in ("len", "getitem") for m, _k, _d in e["rust_methods"]):
        raise TemplateError("%s states sequence_of %s and a len / getitem protocol method: both would be its len / get"
                            % (e["name"], seq))
    get = got[0]
    length = names.take("len", "the length of %s (sequence_of)" % seq)
    empty = names.take("is_empty", "the emptiness of %s (sequence_of)" % seq)
    item = names.take("get", "the item of %s (sequence_of)" % seq)
    return ["    /// Python's `len(model)`: the number of items [`Self::%s`] answers (the core's list)." % get,
            "    pub fn %s(&self) -> Result<usize> {" % length,
            "        let answer = self.%s()?;" % get,
            "        Ok(answer.list(\"\").map_or(0, |items| items.len()))",
            "    }",
            "",
            "    /// True when [`Self::%s`] is 0." % length,
            "    pub fn %s(&self) -> Result<bool> {" % empty,
            "        let n = self.%s()?;" % length,
            "        Ok(n == 0)",
            "    }",
            "",
            "    /// Python's `model[i]`: item `index` (from 0) of [`Self::%s`]'s answer, as the core nests it." % get,
            "    pub fn %s(&self, index: usize) -> Result<FunctionOutput> {" % item,
            "        let mut items = match self.%s()?.take(\"\") {" % get,
            "            Some(FunctionOutput::List(v)) | Some(FunctionOutput::Tuple(v)) => v,",
            "            _ => Vec::new(),",
            "        };",
            "        if index < items.len() {",
            "            Ok(items.swap_remove(index))",
            "        } else {",
            "            Err(Error::adapter(\"IndexError\", format!(\"index {index} is out of range for {} items\", "
            "items.len())))",
            "        }",
            "    }",
            ""]


def estimator_rs(e):
    # (lane left-rust: `name` the struct's (rust_type: make_scorer -> MakeScorer), `core` the class's name the core and
    # Python know it by: every C literal, the members' Python name, the docs' Python class)
    core = e["name"]
    name = rust_type(core, "estimator %s" % core)
    builder = name + "Builder"
    prefix = "M_%s__" % name.upper()
    held_types = bool(e["held"])
    struct_doc = doc(str(e["doc"])) + renamed_doc(core, name.lower(), "", core.lower())
    if e.get("python_def"):
        struct_doc += ["///", "/// Python makes it with `%s(...)`; here its builder." % e["python_def"]]
    # lane thin4-g1 (D4, docs-once): THE TABLE X said once for the type (was one line on every method taking X)
    table = [x["public"] for x, _k, _d in e.get("rust_methods") or [] if x.get("x_table")]
    if table:
        struct_doc += ["///", "/// The X of %s may be a `Table` (numbers, texts and categorical columns, "
                       "MOJOLEARN_X_TABLE): give it as `&table`; its columns are lent for the call."
                       % ", ".join("`%s`" % t for t in table)]
    setters = Names("%sBuilder" % name, (), BUILDER_HELPERS)  # (a parameter named set / build: NameClash, rule 2)
    none_only = [p["name"] for p in e["params"] if value_type(p) is None]
    builder_doc = ["/// The builder of [`%s`]: one setter per parameter of the Python class `%s`." % (name, core)]
    if none_only:
        builder_doc += ["///", "/// Parameters whose only value is their default (None) have no setter: %s." % ", ".join(
            "`%s`" % n for n in none_only)]
    if e.get("kwargs") and not held_types:
        builder_doc += ["///", "/// [`%s::set`] also takes its **kwargs alias names: they pass through to the core." % builder]
    # (the plain build: every type but a held, construct_with or construct_input one; a dict_delivered type has it too,
    # beside its build_named)
    plain_build = not (e.get("construct_with") or e.get("construct_input"))
    out = []
    if held_types:
        out += struct_doc
        out += ["///",
                "/// Made by [`%s::builder`] with the Python class's parameters: only the ones set are sent; the core"
                % name,
                "/// applies every default, check and refusal text. Fitted in place; dropping it frees its core state.",
                "#[derive(Debug)]",
                "pub struct %s {" % name,
                "    inner: Estimator,",
                "}",
                ""]
        out += builder_doc
        out += ["#[derive(Clone, Debug, Default)]", "#[must_use]", "pub struct %s {" % builder, "    params: Params,",
                "}", "",
                "impl crate::runtime::SessionBuilder for %s {" % builder, "    #[doc(hidden)]",
                "    fn settings(self) -> (&'static std::ffi::CStr, Params) {",
                "        (%s, self.params)" % c_lit(core), "    }", "}", ""]
    else:
        # lane thin6-g1 (decided item 7): THE ESTIMATOR SHELL is one runtime macro (the type, its builder with `set`,
        # `builder()`, `from_inner`, From<&T> for Value and, `plain`, the one-call build): ~45 generated lines each
        # before, the same public API and rustdoc
        out += ["crate::runtime::estimator_type! {"] + ["    " + x for x in struct_doc] + ["    %s," % name]
        out += ["    " + x for x in builder_doc]
        out += ["    %s, %s, %s" % (builder, c_lit(core), "plain" if plain_build else "custom"), "}", ""]
    out += ["impl %s {" % builder]
    # LAYER 2 (lane thin-g1, adapters-dedup-PLAN.md: Rust macros from one table): the setters are ONE
    # `crate::runtime::setters!` table, a row per parameter (its doc, `ident(Type) c"name" => |value| <its Value>;`),
    # which the macro expands to the same `pub fn ident(mut self, value: Type) -> Self` the template wrote whole before
    # (same public API and rustdoc; 6 lines per setter -> its doc and one row)
    out += ["    crate::runtime::setters! {"]
    # (2026-12-17) every required parameter has a setter (or the builder's `set` by name): plan.check_required_given
    plan.check_required_given(LANG, "constructor %s" % core, e["params"],
                              {p["name"] for p in e["params"] if value_type(p) is not None})
    for p in e["params"]:
        typed = value_type(p)
        if typed is None:
            continue
        ty, expr = typed
        try:
            # (audit left-rust: a parameter named as the builder's own `set` / `build` fails generation, NameClash;
            # was a silent `set_` / `build_`, which no manifest parameter took)
            stem = rust_ident(p["name"], "%s(%s)" % (name, p["name"]))
            ident = setters.take(stem, "parameter %s" % p["name"], p["name"])
        except TemplateError as why:
            # lane FIX-TEMPLATES: no setter of its own (the builder's `set(name, value)` still takes it by name)
            out += ["    // LEFT: %s(%s): its setter: %s" % (name, p["name"], " ".join(str(why).split()))]
            continue
        if plain_build and not held_types:
            # the forms test's typed construction (forms_typed_rs): the type and each setter by core name
            FORMS["estimators"].setdefault(core, {"type": name, "setters": {}})["setters"][p["name"]] = (ident, ty)
        text = "%s Python default: `%s`%s." % (str(p["doc"]).rstrip(".") + ".", default_shown(p),
                                               "; required" if p.get("required") else "")
        # (lane rust-offered, (d) "no parameter doc is repeated per setter": the device / numeric_mode setters no longer
        # append "Kernels exist for: ...; the linked library runs one column" (512 copies): the type's
        # kernel_devices() / kernel_modes() (estimator_members!) give the list and say it once)
        # lane thin6-g1 (decided item 7): the parameter's doc on its row's own line (`#[doc = "..."]`, the macro's
        # attribute): one line per typed setter, the same rustdoc (was its `///` block above the row)
        docs = doc(text, "        ") + renamed_doc(p["name"], ident, "        ")
        # (lane adapters-thin, row 9: every ARRAY of a construction is lent, the core decides view or copy: no
        # "lent" param list here)
        out += ["        %s %s(%s) %s => |value| %s;" % (doc_attr(docs), ident, ty, c_lit(p["name"]),
                                                       expr % {"v": "value"})]
    out += ["    }", ""]
    if held_types:
        out += ["    /// Any parameter by its Python name, as any [`Value`] (the core refuses an unknown name in Python's",
                "    /// words%s)." % ("; its **kwargs alias names pass through to the core" if e.get("kwargs") else ""),
                "    pub fn set(mut self, name: &str, value: impl Into<Value>) -> Self {",
                "        self.params.set(name, value);",
                "        self",
                "    }",
                ""]
    # W2-GEN T-CR: "construct_input": "data" (WaveletPacket(data, ...)): the builder's build takes the data and fits
    data_fit = None
    held = [({"name": h["param"]}, {"name": h["method"]}) for h in e["held"]]
    for p, dm in [({"name": d["param"]}, {"name": d["method"]}) for d in e["dict_delivered"]]:
        # lane adapt2 (lm2b GEN 3): the value's dict form (named arrays); lane adapters-thin (row 35): sent as given, the
        # named block of ONE construction call, which the core delivers to the "delivered_by" method (the counts are
        # the core's: no DICT of counts, no second call)
        arg = rust_ident(p["name"], name)
        out += ["    /// Makes the estimator with `%s` given as NAMED ARRAYS (Python's dict form), delivered to `%s` in" % (
                    p["name"], dm["name"]),
                "    /// the same construction call; the core checks both, in Python's words.",
                "    pub fn build_named(self, %s: &[(&str, ArrayRef<'_>)]) -> Result<%s> {" % (arg, name),
                "        let inner = Estimator::make_block_static(%s, self.params, %s, None)?;" % (c_lit(core), arg),
                "        Ok(%s { inner })" % name,
                "    }",
                ""]
    if held:
        # lane adapt2 (nn2b2 W1, offer.held_arrays): the arrays the estimator keeps, borrowed MUTABLY for its life
        # ('p), bound once through the hidden delivering method and passed as every held array. Lane w682b: each is an
        # ArrayMut (made only from a mutable borrow), so a shared slice given as an array the core writes at every
        # step is a compile error; it was `&[ArrayRef<'p>]`, which ArrayRef::new of a shared slice also gave
        hp, hm = held[0]
        arg = rust_ident(hp["name"], name)
        out += ["    /// Makes the estimator over `%s` (the caller's arrays, borrowed mutably for the estimator's life:" % (
                    hp["name"]),
                "    /// the core writes them in place at every step; each an [`ArrayMut`]), handed once to `%s`;" % (
                    hm["name"]),
                "    /// the core checks every value, in Python's words.",
                "    pub fn build<'p>(self, %s: &[ArrayMut<'p>]) -> Result<%s<'p>> {" % (arg, name),
                # ABI 14 (lane adapters2; core-state row 28): the kept arrays are the construction's array block, in
                # ONE call (Estimator::make_block_static); no bind call after it
                "        let block_: Vec<(&str, ArrayRef<'_>)> = %s.iter().map(|a| (\"\", a.array())).collect();" % arg,
                "        let inner = Estimator::make_block_static(%s, self.params, &block_, None)?;" % c_lit(core),
                "        Ok(%s { inner, held: %s.iter().map(ArrayMut::array).collect() })" % (name, arg),
                "    }",
                "}",
                ""]
    elif e.get("construct_with"):
        # nn3 (construct_with): made by name, the named_arrays param the construction's array block, which the core
        # hands to the named method in the same call. (lane left-rust: no Rust form of that method is needed, the build
        # never calls it: the refusal "which Rust does not offer" LEFT Mamba1/2/3Block and TransformerBlock; deleted)
        na = next((p["name"] for p in e["params"] if p.get("reading") == "named_arrays"), "arrays")
        out += ["    /// Makes the estimator, then hands it `%s` (Python's dict of arrays by name) through" % na,
                "    /// `%s`; the core checks both, in Python's words (a refusal of the second frees the state)." % (
                    e["construct_with"]),
                "    pub fn build(self, %s: &[(&str, ArrayRef<'_>)]) -> Result<%s> {" % (rust_ident(na, name), name),
                # ABI 14 (lane adapters2; core-state row 28): the named arrays are the construction's block, ONE call
                "        let inner = Estimator::make_block_static(%s, self.params, %s, None)?;" % (
                    c_lit(core), rust_ident(na, name)),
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
                c_lit(core), rust_str(data_fit["arrays"][0]["name"]), arg)
            sig = "    pub fn build(self, %s: %s) -> Result<%s> {" % (arg, ty, name)
        else:
            make = "        let inner = Estimator::make_block_static(%s, self.params, &[], Some(data.into()))?;" % (
                c_lit(core))
            sig = "    pub fn build<'a>(self, data: impl Into<View<'a>>) -> Result<%s> {" % name
        out += ["    /// Makes the estimator and fits it on its data (Python's `%s(%s, ...)`: the constructor takes the" % (
                    core, e["construct_input"]),
                "    /// data and fits); the constructor checks run first, in Python's words. The values given are lent to",
                "    /// the core (no copy) and kept by the estimator.",
                sig,
                make,
                "        Ok(%s { inner })" % name,
                "    }",
                "}",
                ""]
    else:
        # (the plain build is the estimator_type! macro's `plain` arm)
        out += ["}", ""]
    out += object_structs(e)
    # the method lookups, one per method, made at the first call (none for get_feature_names_out: the core answers it)
    cells = {}
    for m, kind, _ in e["rust_methods"]:
        cell = prefix + rust_ident(m["name"], name).upper()
        cells[m["name"]] = cell
        if kind == "names" or m is data_fit or iterated_rs(e, m) is not None:
            # (lane w17-core, cpc1-0092 rust.log dead_code: the constructing fit runs in its builder's build(data),
            # Estimator::make_block_static by name, never through a cell: BatchFeed / WaveletPacket fit; an iterated
            # method is its window method's calls, `lazy_rs`: LeavePOut.split)
            continue
        out.append("static %s: MethodCell = MethodCell::new(%s, %s);" % (cell, c_lit(core), c_lit(m["name"])))
    if cells:
        out.append("")
    names = Names(name, LANGUAGE_WORDS, struct_helpers(e))
    STRUCT_NAMES[core] = names  # (the named constructors' impl, estimators_text, avoids every one of them)
    out += ["impl %s {" % name]
    body = []
    if held_types:
        body += ["    /// A builder with every parameter at the Python class's default.",
                 "    pub fn builder() -> %s {" % builder,
                 "        %s::default()" % builder,
                 "    }",
                 ""]
    body += varargs_rs(e, name, builder, names, plain_build and not held_types and not e["dict_delivered"])
    # lane FIX-TEMPLATES: a method or attribute whose Rust name the naming rule cannot give is LEFT with its reason
    # (reached by name through `as_estimator()`), never a raise
    for m, kind, detail in e["rust_methods"]:
        if m is data_fit:
            continue  # its builder's build(data) runs it (construct_input data)
        try:
            lazy = iterated_rs(e, m)
            if lazy is None:
                body += method_rs(e, m, kind, detail, cells[m["name"]], names)
                METHODS_WRITTEN.setdefault(core, set()).add(m["name"])  # (lane w658: written, not LEFT)
            else:
                # lane adapters-thin (leftover, manifest "iterated": LeavePOut.split over split_window): the public
                # method is Python's generator as Rust walks it. Lane w17-core: the crate-private whole-answer form
                # (`<name>_all`) and its cell are gone: nothing called them (cpc1-0092 rust.log dead_code, split_all /
                # split_all_with / M_LEAVEPOUT__SPLIT); the conformance runner reaches split by name
                body += lazy_rs(m, lazy, names)
        except (TemplateError, KeyError) as why:
            body += ["    // LEFT: %s.%s: %s" % (name, m["name"], " ".join(str(why).split())), ""]
    body += sequence_rs(e, names)
    for a, typed in e["rust_attributes"]:
        try:
            body += attribute_rs(e, a, typed, names)
            if a.get("sparse_form"):
                # audit w1107a: coef_ after sparsify(), read nested as a CSR container attribute is
                key = plan.sparse_accessor(a["name"])
                ident = names.take(rust_ident(key, "%s.%s" % (e["name"], key)), "attribute %s (sparse form)" % a["name"],
                                   a["name"])
                body += doc(plan.SPARSE_FORM_DOC % ("`%s`" % a["name"]), "    ") + [
                    "    pub fn %s(&self) -> Result<FunctionOutput> {" % ident,
                    "        self.inner.attribute_nested(%s)" % c_lit(a["name"]), "    }", ""]
        except (TemplateError, KeyError) as why:
            body += ["    // LEFT: %s.%s: %s" % (name, a["name"], " ".join(str(why).split())), ""]
    # lane thin6-g1 (decided item 7): every one-call method and accessor is ONE row of `members!` (fold_members)
    out += fold_members(body)
    # lane thin4-g1 (D4, docs-once): the members every estimator has are ONE macro of the runtime (their docs written
    # once there, the class's name in the text): estimator_members! and model_file_members!; the type gives them its
    # one private constructor from_inner (lane thin6-g1: estimator_type! writes it, a held type here). (Deleted: ~70
    # generated lines per estimator, docs and bodies.)
    if held_types:
        out += ["    fn from_inner(inner: Estimator) -> Self {",
                "        %s { inner, held: Vec::new() }" % name,
                "    }",
                ""]
    out += ["    crate::runtime::estimator_members!(%s, [%s], [%s]);" % (
                rust_str(core), ", ".join(rust_str(d) for d in e["devices"]),
                ", ".join(rust_str(x) for x in e["modes"]))]
    if e["model_file"] is not None:
        # W2-GEN T-CR (ABI 11, the manifest's "model_file" / "model_format"): the core's model file of this class
        # (lane thin6-g1: each constant's doc on its own line)
        fmt = e.get("model_format")
        out += ["    #[doc = \"Does the core serve this class's MODEL FILE (save / load)?\"] pub const HAS_MODEL_FILE: "
                "bool = %s;" % ("true" if e.get("model_file") else "false"),
                "    #[doc = \"The format tag of its model file (None: no model file).\"] pub const MODEL_FORMAT: "
                "Option<&'static str> = %s;" % ("Some(%s)" % rust_str(fmt) if isinstance(fmt, str) and fmt else "None")]
    if e["model_file"] is not False:
        out += ["    crate::runtime::model_file_members!(%s, %s);" % (rust_str(core), c_lit(core))]
    out += ["}", ""]
    if held_types:
        out += ["impl From<&%s> for Value {" % name,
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


#: the members of the runtime's SessionEstimator a method's name must not take (such a method is `call`ed by its name)
SESSION_ESTIMATOR_OWN = {"call", "attribute", "model", "class_name", "tensor", "clone"}


def session_methods_rs(estimators):
    """lane w897: the methods of the library's classes as members of an estimator of a session, by their references' names,
    each the one call of that name (runtime.rs SessionEstimator::call); [] for a manifest without a Session."""
    if not any(m["calls_functions"] for e in estimators for m in e["methods"]):
        return []
    found = {}
    for e in estimators:
        if e["constructs"] or any(m["calls_functions"] for m in e["methods"]):
            continue
        for m in e["methods"]:
            if m.get("protocol") is None and not m["hidden"]:
                try:
                    found.setdefault(rust_ident(m["public"], "method"), m["public"])
                except TemplateError:
                    continue  # (a name Rust cannot hold: `call`ed by its name)
    out = ["/// The methods of the library's classes, by their references' names: which of them the estimator's class has, the",
           "/// core says.", "impl crate::runtime::SessionEstimator<'_> {"]
    for ident, public in sorted(found.items()):
        if ident not in SESSION_ESTIMATOR_OWN:
            out += ["    /// `%s`, its arguments by position; [`Self::call`] takes keywords too." % public,
                    "    pub fn %s<'a, A: Into<crate::runtime::SessionArg<'a>>>(&mut self, args: impl IntoIterator<Item = A>) "
                    "-> Result<crate::runtime::SessionAnswer> {" % ident,
                    "        self.call(%s, args, &Options::new())" % rust_str(public), "    }"]
    return out + ["}", ""]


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
           "//!"] + HEADER_NAMING + ["//!"]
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
            "    AdmitResult, ArrayMut, ArrayRef, AttributeResult, SparseMatrix, SparseOutput, HeldArrays,",
            "};",
            "#[allow(unused_imports)]",
            "use crate::runtime::{count_of, split_pairs, Windows};",
            "",
            "/// The estimator schema these wrappers were generated from: the linked library must be of the same",
            "/// (`mojolearn_core_schema_hash`), else every construction is refused in words.",
            "pub const SCHEMA_HASH: i64 = %s;" % rust_i64(int(words["schema_hash"]), "schema_hash"),
            "",
            "/// The word of a vendor code (the manifest's `vendor_codes`); `\"unknown\"` for a code it does not name.",
            "pub(crate) fn vendor_word(code: i64) -> &'static str {",
            "    match code {"]
    out += ["        %d => %s," % (code, rust_str(word))
            for word, code in sorted(words["stated"]["vendor_codes"].items(), key=lambda kv: kv[1])]
    out += ["        _ => \"unknown\",",
            "    }",
            "}",
            "",
            "/// A notice category's Python warning class (the manifest's `notice_categories`, read from the core's own",
            "/// lines); `\"Warning\"` for a code it does not name.",
            "pub(crate) fn category_word(code: i64) -> &'static str {",
            "    match code {"]
    out += ["        %d => %s," % (int(code), rust_str(word))
            for word, code in sorted(words["stated"]["notice_categories"].items(), key=lambda kv: kv[1])]
    out += ["        _ => \"Warning\",",
            "    }",
            "}",
            "",
            "/// The identifier an error's class word alone says (the manifest's `error_identifiers`); `\"INTERNAL\"` for a word",
            "/// that says none.",
            "pub(crate) fn error_word(kind: &str) -> &'static str {",
            "    match kind {"]
    out += ["        %s => %s," % (rust_str(kind), rust_str(name))
            for kind, name in plan.error_kind_rows(words["stated"])]
    out += ["        _ => \"INTERNAL\",",
            "    }",
            "}",
            "",
            "/// The operations that change no state of the model they are called on (the manifest's `ops_keep_state`).",
            "pub(crate) fn op_keeps_state(op: i64) -> bool {",
            "    matches!(op, %s)" % " | ".join(
                "%d" % c for c in sorted(words["stated"]["op_codes"][k] for k in words["stated"]["ops_keep_state"])),
            "}",
            "",
            "/// The Mojolearn package version these wrappers were generated with (the manifest's `package_version`).",
            "pub const PACKAGE_VERSION: &str = %s;" % rust_str(str(words["package_version"] or "")),
            ""]
    seen, emitted = set(), []
    constructors = [e for e in estimators if e["constructs"]]
    estimators = [e for e in estimators if not e["constructs"]]
    OFFERED_TYPES.clear()
    STATE_TYPES.clear()
    METHODS_WRITTEN.clear()
    STRUCT_NAMES.clear()
    # (lane adapt2: a type that borrows held arrays, plan "held", is not made from a bare state: Estimator there)
    OFFERED_TYPES.update((e["name"], rust_type(e["name"], e["name"])) for e in estimators
                         if not e["held"] and not e["constructs"])
    structs = {}  # (lane left-rust: core name -> its struct's, rust_type)
    for e in estimators:
        # lane W2-GEN T-CR: a name collision or a form Rust cannot express LEAVES the estimator with its reason
        rs_name = OFFERED_TYPES.get(e["name"]) or rust_type(e["name"], e["name"])
        taken = [n for n in (rs_name, rs_name + "Builder") if n in seen]
        if taken:
            out += ["// LEFT: %s: the Rust name %s is taken" % (e["name"], taken[0]), ""]
            continue
        try:
            lines = estimator_rs(e)
        except (TemplateError, KeyError, TypeError, ValueError) as why:
            out += ["// LEFT: %s: %s" % (e["name"], " ".join(str(why).split())), ""]
            continue
        seen.update((rs_name, rs_name + "Builder"))
        structs[e["name"]] = rs_name
        if e["name"] in OFFERED_TYPES:
            # audit w632a: a struct written by estimator_type! (its from_inner crate-visible): a function that answers
            # ONE new state of this class returns it (function_rs)
            STATE_TYPES[e["name"]] = rs_name
        record("crate", "type %s" % e["name"], e["name"], rs_name)
        record("crate", "type %sBuilder" % e["name"], e["name"], rs_name + "Builder")
        out += lines
        emitted.append(e)
    # lane wire-gen (C56): "<Class>.<method>" is `<Class>::<method>(params)`: the state made by the ENTRY's name (its
    # own params, defaults and checks), a <Class>
    by_class = {}
    for e in constructors:
        cls, method = e["constructs"]
        if cls not in structs:
            out += ["// LEFT: %s: its class %s has no Rust struct in this file" % (e["name"], cls), ""]
            continue
        by_class.setdefault(cls, []).append((e, method))
    for cls, items in by_class.items():
        out.append("impl %s {" % structs[cls])
        # (lane left-rust; audit left-rust: every member its struct took, a name defined twice across the type's impls
        # being a Rust error; its runtime helpers stay helpers (rule 2: a constructor meeting one fails generation);
        # one meeting another core member takes rule 3. Sequential.load is `load` beside the model file's load_bytes)
        struct_names = STRUCT_NAMES[cls]
        names = Names("%s (constructors)" % structs[cls], struct_names.used - struct_names.helpers,
                      struct_names.helpers)
        for e, method in items:
            wanted = rust_ident(method, e["name"])
            try:
                ident = names.take(wanted, "constructor %s" % e["name"], core=method)
            except TemplateError as why:
                out += ["    // LEFT: %s: %s" % (e["name"], " ".join(str(why).split())), ""]
                continue
            out += doc("Python's `%s.%s(...)`: %s Its parameters (by their Python names, the core checks them): %s." % (
                cls, method, str(e.get("doc", "")).rstrip(".") + ".",
                ", ".join("`%s`" % p["name"] for p in e["params"]) or "none"), "    ")
            out += fallback_doc("%s.%s" % (cls, method), wanted, ident)
            out += ["    pub fn %s(params: Params) -> Result<%s> {" % (ident, structs[cls]),
                    "        Ok(%s { inner: Estimator::make_static(%s, params)? })" % (structs[cls], c_lit(e["name"])),
                    "    }", ""]
        out += ["}", ""]
    out += session_methods_rs(estimators)
    # (2026-12-14: `estimators::registry`, the conformance runner's table of the generated types behind the test-only
    # `conformance` feature, is deleted with tests/conformance.rs: the Rust adapter's test is its forms test over the
    # stub library, tests/stub_forms.rs and the generated tests/stub_forms_typed.rs)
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


def cell_rs(f, pad, cell):
    """The static of a function's cell: its path and its outputs' forms."""
    return ["%sstatic %s: FunctionCell = FunctionCell::formed(%s, &[%s]);" % (pad, cell, c_lit(f["path"]), function_forms(f))
            if function_forms(f) else "%sstatic %s: FunctionCell = FunctionCell::new(%s);" % (pad, cell, c_lit(f["path"])), ""]


def body_rs(f, ind, names):
    """A class's method body (plan.method_bodies): its cell alone, private, which its class's row or method calls; no
    function and no call builder."""
    where = "function %s" % f["path"]
    cell = names.take("F_" + rust_ident(f["name"], where).upper(), where + " (its id)")
    FORMS["cells"][f["path"]] = cell
    return cell_rs(f, ind, cell)


def setter_row(where, arg, ty, stmt):
    """The row of an optional argument in a `call_builder!` / `held_setters!` table. The statement names the argument, or
    generation FAILS (`no_unused_parameters` reads `fn` definitions, and the macro writes this one)."""
    if not re.search(r"\b%s\b" % re.escape(arg), _rs_code_only(stmt)):
        raise UnusedParameter("rust_template: %s: the statement %s never sends the argument %s" % (where, stmt, arg))
    return "%s: %s = %s;" % (arg, ty, stmt)


def function_rs(f, ind, names):
    where = "function %s" % f["path"]
    ident = names.take(rust_ident(f["name"], where), where, f["name"])
    struct = camel(f["name"], where)
    if struct in names.used and f["name"] != f["name"].lower():
        struct += "Upper"  # the naming rule (Names.take), in the call builder's CamelCase (lane FIX-TEMPLATES)
    struct = names.take(struct, where + " (its call builder)")
    cell = names.take("F_" + ident.upper(), where + " (its id)")
    FORMS["cells"][f["path"]] = cell
    arrays = {a["name"]: a for a in f["arrays"]}
    params = {p["name"]: p for p in f["params"]}
    required, optional = [], []
    # (the scope names the module too: linalg.hilbert(n) and signal.hilbert(x, N) each have a call builder Hilbert, in
    # their own Rust modules; one scope for both read N's `n` as a clash with the other function's n)
    call_names = Names("%s.%s" % (f["path"].rsplit(".", 1)[0], struct) if "." in f["path"] else struct, CALL_RESERVED)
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
        filled = f["tree_filled"]
        if filled and n == filled[0]:
            # lane adapters-thin (row 6, plan "tree_filled"): an array as itself, any other value as ONE TREE under the
            # structure param and its arrays the items list ([`TreeArg`]: the runtime's one tree packer; the core writes
            # the structure text). (Deleted: DigestValue, digest_parts.)
            stmt = "tree_arg(%s, %s, %s, %s.into())" % (c_lit(n), c_lit(filled[1]), c_lit(filled[2]), arg)
            required.append((arg, "impl Into<TreeArg<'a>>", stmt,
                             "the value: an array, or any structure as ONE TREE ([`TreeArg::tree`])", False))
            continue
        if filled and n in (filled[1], filled[2]):
            continue  # (no argument of its own: the tree's)
        if s["array"]:
            a = arrays[n]
            dtypes = "/".join(str(d) for d in a.get("dtypes", []))
            # lane w682b: an array the core WRITES (the manifest's "inplace": nn.init's tensor, clip_grad_norm_'s
            # grads, every out=) is an ArrayMut, made only from a mutable borrow (runtime.rs), so a shared slice given
            # there is a compile error; it was an ArrayRef, which a read-only `&[T]` also gives, and the core wrote
            # through a pointer derived from a shared borrow. A read-only array keeps its ArrayRef: nothing added
            ty = "ArrayMut" if a.get("inplace") else "ArrayRef"
            written = " (written in place: an [`ArrayMut`] of the caller's storage, borrowed mutably)" if a.get(
                "inplace") else ""
            if a.get("named"):
                # W2-GEN T-CR (an ARRAY LIST of named items): one array per item, keyed "<list>.<name>"
                item = (arg, "impl IntoIterator<Item = (&'a str, %s<'a>)>" % ty,
                        "arrays_named(%s, %s)" % (rust_str(n), "%s.into_iter().map(|(item, array)| (item, array.array()))"
                                                  % arg if a.get("inplace") else arg),
                        "the named arrays `%s` (%s), one per item (a name \"\": an unnamed item)%s" % (n, dtypes,
                                                                                                     written),
                        a.get("optional", False))
            elif a.get("or_array"):
                # lane w779 (griddata's xi): one array itself, or `Coordinates(vec![x, y])`, the key once per array
                item = (arg, "impl crate::objects::Points<'a>",
                        "arrays(%s, %s.points())" % (c_lit(n), arg),
                        "the array `%s` (%s), or several as [`crate::objects::Coordinates`]" % (n, dtypes),
                        a.get("optional", False))
            elif a.get("list"):
                # W2-GEN T-CR (an ARRAY LIST): the key repeated once per item, in order
                item = (arg, "impl IntoIterator<Item = %s<'a>>" % ty,
                        "%s(%s, %s)" % ("arrays_mut" if a.get("inplace") else "arrays", c_lit(n), arg),
                        "the arrays `%s` (%s), in order%s" % (n, dtypes, written), a.get("optional", False))
            else:
                item = (arg, "impl Into<%s<'a>>" % ty, "%s(%s, %s.into())" % (
                            "array_mut" if a.get("inplace") else "array", c_lit(n), arg),
                        "the array `%s` (%s)%s" % (n, dtypes, written), a.get("optional", False))
            parts = [x["name"] for x in f["arrays"] if x.get("part_of") == n]
            if parts:
                # lane forms-a (parity-large-a W-b, THE RECORD SENT AS ITS PARTS): `n` given as a record (read_smiles'
                # outputs): each part it holds sent under its name (record_part), the whole not given
                rec = call_names.take(stem + "_record", "argument %s (its record)" % n)
                sent = "record(%s, &[%s])" % (rec, ", ".join("(%s, %s)" % (rust_str(p), c_lit(p)) for p in parts))
                optional.append((rec, "&'a Outputs", sent, "`%s` as a record of its parts (%s): read_smiles' outputs" % (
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
            item = (arg, ty, "value(%s, %s)" % (c_lit(n), expr % {"v": arg}),
                    "%s (default `%s`)" % (str(p["doc"]).rstrip("."), default_shown(p)), not p.get("required"))
        (optional if item[4] else required).append(item)
    pad = ind
    # (lane last-g1, core11 "one_item_itself": one unnamed item given, the output is that array itself, not a list)
    # (lane w632: a "state" output says how its model is taken: Outputs::take_estimators, function_forms)
    # (audit w632a: ONE state output is the model `call` answers; a state beside other outputs, take_estimator)
    alone = one_state_type(f) is not None
    outs_doc = ", ".join("`%s` (%s%s)" % (o["name"], o["kind"], "; one unnamed array given: the array itself"
                                          if o.get("one_item_itself") else
                                          ("; a new %s, %s" % (o.get("kind_name") or "model",
                                                               "the model `call` answers" if alone else
                                                               "`take_estimator(\"%s\")`" % o["name"])
                                           if o.get("kind") == "state" else "")) for o in f["outputs"])
    out = doc(f["doc"], pad)
    # lane adapter-names: a renamed function (a class-scoped `Class.method`, a keyword) says its core name
    out += renamed_doc(f["path"], ident, pad, f["name"])
    out += ["%s///" % pad, "%s/// Its outputs: %s. Optional arguments through [`%s`]." % (pad, outs_doc or "none", struct)]
    # (lane w846) the arrays' and the outputs' own texts, as a method's (`method_forms_doc`)
    texts = ["`%s`: %s" % (x["name"], md_text(x["doc"])) for x in f["arrays"] + f["outputs"] if x.get("doc")]
    out += (["%s///" % pad] + ["%s/// - %s" % (pad, t) for t in texts]) if texts else []
    # lane adapter-names: a renamed required argument (a keyword: use -> use_) gives its core name
    renamed = ["%s/// Argument `%s`: %s" % (pad, r[0], name_rule.renamed_doc(arg_core[r[0]])) for r in required
               if r[0] in arg_core and renamed_doc(arg_core[r[0]], r[0], pad)]
    out += (["%s///" % pad] if texts and renamed else []) + renamed
    out.append("%spub fn %s<'a>(%s) -> %s<'a> { call_of!(%s) }" % (
        pad, ident, ", ".join("%s: %s" % (r[0], r[1]) for r in required), struct,
        ", ".join([struct] + [r[2] for r in required] + [
            # (set first: the builder's own setter of it replaces it, by its name)
            'keyword(%s, Value::from(%s))' % (rust_str(p["name"]), rust_str(plan.own_language(p, LANG)))
            for p in f["params"] if plan.own_language(p, LANG)])))
    own = []  # the builder's members that are no row of the table: out=, and a `call` that answers no Outputs
    for arg, output in outs:
        own += doc("Python's `out=`: output `%s` written into `dst` (its element count the core's answer for the call; "
                   "its element type the dst's); it is then not among the returned outputs." % output, pad + "    ")
        own += renamed_doc(arg_core.get(arg, arg), arg, pad + "    ")
        own += ["%s    pub fn %s<T: ArrayElement>(mut self, dst: &'a mut [T]) -> Self {" % (pad, arg),
                "%s        self.call.out(%s, dst);" % (pad, c_lit(output)),
                "%s        self" % pad,
                "%s    }" % pad, ""]
    # audit w632a (read_h5ad's adata, import_model's program, importers.onnx.read's graph): a function that answers ONE
    # new state returns the caller's model of the output's declared class (its struct, when estimators.rs writes one;
    # else the Estimator of its class), as Python returns it: `let d = read_h5ad(path).call()?; d.get(...)`. Made once
    # per call from the state the call answered (Outputs::take_estimator): no data copied; it drops, the state is freed
    state_type = one_state_type(f)
    answer = OBJECT_ANSWERS.get(f["path"])
    if answer is not None:
        # lane w779 (plan.object_answers: make_interp_spline and its like): the object that holds the outputs, whose rules
        # read the values given (`objects_rs` writes its row and its type)
        kind = "objects::%s" % type_ident(answer["makes"], f["path"])
        own += ["%s    /// Runs it: one `mojolearn_function_call` (the function found once per process, by its path); its "
               "outputs are what the [`%s`] holds (`held().array(\"c\")`)." % (pad, kind),
               "%s    pub fn call(self) -> Result<%s<'static>> {" % (pad, kind),
               "%s        let outputs = self.call.run(&%s)?;" % (pad, cell),
               "%s        crate::objects::answered(&objects::%s, &self.call, outputs)" % (pad, object_row(answer["name"])),
               "%s    }" % pad]
    elif state_type is not None:
        taken = "outputs.take_estimator(%s)?" % rust_str(f["outputs"][0]["name"])
        own += ["%s    /// Runs it: one `mojolearn_function_call` (the function found once per process, by its path); its "
               "new `%s` the model of its class, owned by the caller." % (pad, f["outputs"][0]["name"]),
               "%s    pub fn call(self) -> Result<%s> {" % (pad, state_type),
               "%s        let outputs = self.call.run(&%s)?;" % (pad, cell),
               "%s        Ok(%s)" % (pad, taken if state_type == "crate::runtime::Estimator" else
                                     "%s::from_inner(%s)" % (state_type, taken)),
               "%s    }" % pad]
    parts = ["[call]"] if answer is None and state_type is None else []
    if SESSION and plan.in_session(f):
        # lane w885: the same builder run in a session (runtime.rs FunctionCall::run_in)
        parts.append("[call_in %s %s]" % (SESSION[0], SESSION[1]))
    # the builder's type and the members every builder has are runtime.rs `call_builder!`'s; here its data, a row per
    # optional argument
    out.append("%scall_builder! { %s => %s<'a>, %s%s;" % (pad, ident, struct, cell, "".join(" " + p for p in parts)))
    for arg, ty, stmt, text, _ in optional:
        out += doc(text + ".", pad + "    ")
        out += renamed_doc(arg_core.get(arg, arg), arg, pad + "    ")  # lane adapter-names: a renamed keyword's core name
        out.append("%s    %s" % (pad, setter_row(where, arg, ty, stmt)))
    out.append("%s}" % pad)
    if own:
        out += ["%simpl<'a> %s<'a> {" % (pad, struct)] + own + ["%s}" % pad]
    # lane forms-a: outputs in a container or cut by their lengths (plan.container_of: FunctionOutput::Items / Rows /
    # Parts). (lane behind-c-a, E4: no "follows" fact: mojolearn_function_call_form answers an output that follows an
    # input's dtype in it, so the cell carries the forms only; lane w630a: no by-key outputs, genfix4 G4-1's form, deleted
    # with read_h5ad's `elements`)
    out += cell_rs(f, pad, cell)
    # the forms test's typed call (forms_typed_rs): the wrapper, its required arguments in order (name, type, core name)
    # and each optional argument's builder method by core name
    FORMS["functions"][f["path"]] = {
        "ident": ident, "module": f["module"],
        "required": [(r[0], r[1], arg_core.get(r[0], r[0])) for r in required],
        "optional": {arg_core.get(o[0], o[0]): (o[0], o[1]) for o in optional},
        # lane w656 (T9): each optional argument's setter (name, type, statement, doc), for a frozen distribution's
        # setters (`frozen_rs`: the same statements, into its held arguments)
        "setters": {arg_core.get(o[0], o[0]): (o[0], o[1], o[2], o[3]) for o in optional}, "struct": struct}
    return out


def one_state_type(f):
    """audit w632a: the type a function's `call` answers when its one output is ONE new state (kind "state"): its
    declared class's struct (`crate::estimators::SingleCellData`, when estimators_text wrote it: STATE_TYPES), else
    `crate::runtime::Estimator`; None for any other function (it answers its Outputs)."""
    outs = f.get("outputs") or []
    if len(outs) != 1 or outs[0].get("kind") != "state" or outs[0].get("conditional"):
        return None
    cls = outs[0].get("kind_name") or ""
    return "crate::estimators::%s" % STATE_TYPES[cls] if cls in STATE_TYPES else "crate::runtime::Estimator"


def function_forms(f):
    """The OutputForm items of a function (runtime apply_forms): states and one handle (contract K8) and, lane
    adapters-thin, each output the core answers nested (`nested`: no dst, read whole: a split, a list and, thin6-core
    M1, a container output) and each sizes output (`sizes`: not offered), joined, or "" when none. (Deleted, lane
    thin6-g1: the kept container of a function output, thin6-core M1; a flag by plan `bool_outputs`, which the core
    answers dtype BOOL now, thin6-core M3.)"""
    items = []
    sizes = set(f.get("sizes_outputs") or [])
    state_rows = set(f.get("state_rows_outputs") or [])
    for o in f["outputs"]:
        if o["name"] in sizes:
            items.append("OutputForm { name: %s, sizes: true, ..OutputForm::BASE }" % rust_str(o["name"]))
            continue
        # lane forms-a round 2 (lane wiring-core's function output keys): NEW states as the core's (family, handle) rows
        # (state_rows_outputs, lane thin3-g1: its families output is a sizes output), one handle of a known family
        # (handle_family; lane adopt-rust-mojo R17: the given_param is the CORE's, answered as "@given.<output>" in the
        # call's RESULT, so `given` is no longer emitted)
        if o["name"] in state_rows or o.get("kind") == "state":
            # lane w632 (a parity defect: read_h5ad's adata, import_model's program, importers.onnx.read's graph): a
            # "state" output is ONE state as the core's [family, handle] words, the one-row form of the (family,
            # handle) rows; it was left an i64 array, two numbers no method can be called on and no one frees. Now
            # Outputs::take_estimators gives the caller's Estimator of its own class, as Python's object of that
            # class; once per call, no copy of data
            items.append("OutputForm { name: %s, state_rows: true, ..OutputForm::BASE }" % rust_str(o["name"]))
            continue
        if "handle_family" in o:
            items.append("OutputForm { name: %s, handle: true, handle_family: %d, ..OutputForm::BASE }" % (
                rust_str(o["name"]), int(o["handle_family"])))
            continue
        if o.get("nested"):
            items.append("OutputForm { name: %s, nested: true, ..OutputForm::BASE }" % rust_str(o["name"]))
    return ", ".join(items)


def emit_functions(node, ind, where):
    out = []
    names = Names(where)
    if node["items"]:
        out += ["%s#[allow(unused_imports)]" % ind,
                "%suse crate::runtime::{ArrayElement, ArrayMut, ArrayRef, FunctionCall, FunctionCell, Outputs, Result, "
                "Value};" % ind,
                "%s#[allow(unused_imports)]" % ind,
                "%suse crate::runtime::TreeArg;" % ind,
                "%s#[allow(unused_imports)]" % ind,
                "%suse crate::runtime::{call_builder, call_of, held_methods, held_setters, OutputForm};" % ind, ""]
    made = []
    for f in node["items"]:
        # lane FIX-TEMPLATES: a function the Rust form cannot name or map is LEFT with its reason, never a raise
        try:
            out += body_rs(f, ind, names) if f["path"] in BODIES else function_rs(f, ind, names)
            made.append(f)
        except (TemplateError, KeyError) as why:
            out += ["%s// LEFT: %s: %s" % (ind, f["path"], " ".join(str(why).split())), ""]
    for module, (_holds, fs) in plan.frozen_modules(made).items():
        try:
            out += frozen_rs(module, fs, ind, names, FROZEN_LAWS.get(module))
        except (ValueError, KeyError) as why:
            out += ["%s// LEFT: the frozen form of %s: %s" % (ind, module, " ".join(str(why).split())), ""]
    held = plan.objects(made)
    if held:
        try:
            out += objects_rs(held, ind, names, where)
        except (ValueError, KeyError) as why:
            out += ["%s// LEFT: the objects that hold a fit: %s" % (ind, " ".join(str(why).split())), ""]
    for seg, child in node["mods"].items():
        names.take(seg, "module %s" % seg)
        out += ["%s/// The public module `%s`." % (ind, seg), "%spub mod %s {" % (ind, seg)]
        out += emit_functions(child, ind + "    ", where + "." + seg)
        out += ["%s}" % ind, ""]
    return out


#: lane w805: plan.frozen_laws of the offered functions, set by functions_text
FROZEN_LAWS = {}

#: plan.method_bodies of the offered functions, set by functions_text
BODIES = {}


def frozen_rs(module, fs, ind, names, law=None):
    """`law`: lane w805, plan.frozen_laws' record of the module: the method `law()`, the builder of make_distribution for this
    distribution (`stats::gamma::frozen(&a).law().call()`, SciPy's make_distribution(stats.gamma)), whose own first argument is
    a name: Rust has no second form of a function.

    lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4; plan.frozen_modules): scipy.stats' frozen distribution in the
    module's `mod`, in the builder idiom the function forms use: `let d = norm::frozen().loc(&loc).scale(&scale);`
    then `d.cdf(&x).call()`. `frozen(..)` takes the function forms' required arguments after their first (a shape
    parameter: `t::frozen(&df)`), its setters are theirs (the same names, types and statements, into the held
    arguments: runtime `Held`), and each method `cdf(&self, x)` is the function's builder `cdf(x, ..)` with the held
    arguments applied: the same call, so the same answer, bit for bit. Nothing is checked or computed here. Lane w705b:
    a method takes its function's own required arguments (none: `d.mean().call()`); its own optional ones are the
    builder's setters (`d.rvs().size(3).random_state(0).call()`)."""
    holds = plan.frozen_modules(fs)[module][0]
    first = FORMS["functions"][fs[0]["path"]]
    required = [r for r in first["required"] if r[2] in holds]
    for f in fs:
        rec = FORMS["functions"][f["path"]]
        if [r[2] for r in rec["required"]] != [s["name"] for s in plan.frozen_own(f)[0]] + [r[2] for r in required] \
                or {n for n in rec["setters"] if n in holds} != {n for n in first["setters"] if n in holds}:
            raise TemplateError("%s: its functions do not take the same held arguments" % module)
    ctor = names.take("frozen", "the frozen form of %s" % module)
    typ = names.take("Frozen", "the frozen type of %s" % module)
    pad = ind + "    "
    fields = [(r[0], r[0]) for r in required]
    out = ["%s#[allow(unused_imports)]" % ind, "%suse crate::runtime::Held;" % ind, ""]
    out += doc("The frozen form of `%s` (scipy.stats' frozen distribution): it holds the arguments [`%s`] takes and "
               "its setters give, and each method is the function of that name with them (the same call, so the same "
               "answer, bit for bit)." % (module, ctor), ind)
    out += ["%s#[derive(Clone, Debug)]" % ind, "%spub struct %s<'a> {" % (ind, typ)]
    out += ["%s%s: ArrayRef<'a>," % (pad, fd) for fd, _ in fields]
    out += ["%sheld: Held<'a>," % pad, "%s}" % ind, ""]
    out += doc("Freezes `%s`: the required arguments here, the optional ones through the setters of [`%s`]." % (
        module, typ), ind)
    out += ["%spub fn %s<'a>(%s) -> %s<'a> {" % (ind, ctor, ", ".join("%s: %s" % (r[0], r[1]) for r in required),
                                                 typ),
            "%s%s { %s }" % (pad, typ, ", ".join(["%s: %s.into()" % (fd, arg) for fd, arg in fields]
                                                 + ["held: Held::default()"])),
            "%s}" % ind, "", "%simpl<'a> %s<'a> {" % (ind, typ), "%sheld_setters! {" % pad]
    row = pad + "    "
    for core in [n for n in first["setters"] if n in holds]:
        arg, ty, stmt, text = first["setters"][core]
        if not (stmt.startswith("array(") or stmt.startswith("value(")):
            raise TemplateError("%s: the setter %s is no single array or value (%s)" % (module, core, stmt))
        out += doc(text + ".", row)
        out.append(row + setter_row(module, arg, ty, stmt))
    out += ["%s}" % pad, "%sheld_methods! {" % pad]
    for f in fs:
        rec = FORMS["functions"][f["path"]]
        mine = [r for r in rec["required"] if r[2] not in holds]
        out += doc("[`%s`] (`%s`) with the held arguments: run it with `.call()`." % (rec["ident"], f["path"]), row)
        out.append("%s%s(%s) -> %s<'a>, [%s];" % (row, rec["ident"], ", ".join("%s: %s" % (r[0], r[1]) for r in mine),
                                                  rec["struct"], ", ".join(fd for fd, _ in fields)))
    out.append("%s}" % pad)
    if law:
        rec = FORMS["functions"][law["object"]["fit"]["path"]]
        targets = dict(law["names"])
        if [r[2] for r in rec["required"]] != [law["text"]] or any(targets[n] != n for n in first["setters"] if n in holds):
            raise TemplateError("%s: %s takes other arguments" % (module, rec["ident"]))
        out += doc("[`super::%s`] of this distribution: run it with `.call()`." % rec["ident"], pad)
        out += ["%spub fn law(&self) -> super::%s<'a> {" % (pad, rec["struct"]),
                "%s    let mut builder = super::%s(\"%s\");" % (pad, rec["ident"], law["name"])]
        out += ["%s    builder.call.array(c\"%s\", self.%s);" % (pad, targets[r[2]], r[0]) for r in required]
        out += ["%s    self.held.apply(&mut builder.call);" % pad, "%s    builder" % pad, "%s}" % pad, ""]
    out += ["%s}" % ind, ""]
    return out


#: lane w779: {path: its object row} of the functions that answer an object (plan.object_answers), set by functions_text
OBJECT_ANSWERS = {}


def object_row(name):
    """The static of an object's row in its module's `objects`."""
    return "ROW_%s" % name_rule.plain("rust", name).upper()


def objects_rs(rows, ind, names, where):
    """lane w779 (plan.objects): the objects that hold a fit (scipy.interpolate's classes), in a module `objects` of their
    functions' module, under the reference's names: `let s = objects::CubicSpline::builder(&x, &y).with("bc_type",
    "natural").build()?;` then `s.at(&t).call()?`, `s.derivative().call()?`. src/objects.rs is the runtime; written here are
    the rows (`ObjectRow`, `ObjectMethod`: data over the functions' own cells), a type per object with methods, and a
    `builder` per object that takes its arrays in the reference's order. A row with its fit's own name
    (make_interp_spline) has a row alone: the function's `call` answers its object (`function_rs`)."""
    names.take("objects", "module objects")
    pad = ind + "    "
    inner = Names(where + ".objects")
    cells = {}

    def cell(f):
        return "&super::%s" % FORMS["cells"][f["path"]]

    def words(items):
        return "&[%s]" % ", ".join(c_lit(n) for n in items)

    def rules(items):
        return "&[%s]" % ", ".join("ObjectRule { param: %s, value: %s, when: %s }" % (
            c_lit(r["param"]), "RuleValue::Flag(%s)" % ("true" if r["value"] else "false") if isinstance(r["value"], bool)
            else "RuleValue::Count(%d)" % r["value"] if isinstance(r["value"], int)
            else "RuleValue::Word(%s)" % rust_str(r["value"]),
            "Some((%s, %s))" % (c_lit(r["when"][0]), rust_str(r["when"][1])) if r["when"] else "None") for r in items)

    def split(f, taken):
        arrays = {a["name"] for a in f["arrays"]}
        order = [s["name"] for s in f["signature"] if s["name"] in taken]
        return words([n for n in order if n in arrays]), words([n for n in order if n not in arrays])
    out = ["%s/// The objects of this module that hold a fit, by the reference's names." % ind, "%spub mod objects {" % ind,
           "%s#[allow(unused_imports)]" % pad,
           "%suse crate::objects::{held_object, HeldFit, MethodCall, ObjectBuilder, ObjectMethod, ObjectRow, ObjectRule, "
           "OwnValue, RuleValue};" % pad,
           "%suse crate::runtime::{ArrayRef, Outputs};" % pad]
    if any(a.get("or_array") for o in rows for m in o["kind"]["methods"] for a in m["function"]["arrays"]):
        out.append("%spub use crate::objects::Coordinates;" % pad)
    out.append("")
    for o in rows:
        cells[o["name"]] = inner.take(object_row(o["name"]), "the row of %s" % o["name"])
        fit = split(o["fit"], set(o["fit_takes"])) if o["fit"] else ("&[]", "&[]")
        values = [s["name"] for s in o["signature"] if not plan.object_spec(o, s["name"])[0]]
        out.append("%spub(super) static %s: ObjectRow = ObjectRow { %s };" % (pad, cells[o["name"]], ", ".join([
            "name: %s" % rust_str("%s.%s" % (o["module"], o["name"])),
            "fit: %s" % ("Some(%s)" % cell(o["fit"]) if o["fit"] else "None"),
            "fit_arrays: %s" % fit[0], "fit_values: %s" % fit[1],
            "keeps: %s" % words([k for k, _ in o["keeps"]]),
            "numbers: %s" % words([k for k, value in o["keeps"] if value]),
            "takes: %s" % words(values), "holds: %s" % words(o["holds"]), "defaults: %s" % rules(o["defaults"])])))
    out.append("")
    types = {o["name"]: type_ident(o["name"], where) if o["name"][:1].isupper() else camel(o["name"], where) for o in rows}
    for o in rows:
        if o["same_name"]:
            continue  # (its function answers it: `function_rs`)
        typ = inner.take(types[o["name"]], "type %s" % o["name"])
        made = o["makes"] == o["name"]
        out += doc(o["doc"], pad)
        out += renamed_doc("%s.%s" % (o["module"], o["name"]), typ, pad, o["name"])
        if made:
            out += ["%s#[derive(Clone, Debug)]" % pad, "%spub struct %s<'a>(HeldFit<'a>);" % (pad, typ),
                    "%sheld_object!(%s);" % (pad, typ), "%simpl<'a> %s<'a> {" % (pad, typ)]
        else:
            out += ["%s#[derive(Clone, Copy, Debug)]" % pad, "%spub struct %s;" % (pad, typ), "",
                    "%simpl %s {" % (pad, typ)]
        formals, lends = [], []
        for s in o["signature"]:
            is_array, spec = plan.object_spec(o, s["name"])
            if not is_array:
                continue
            arg = rust_ident(s["name"], where)
            if spec.get("list"):
                formals.append("%s: impl IntoIterator<Item = ArrayRef<'a>>" % arg)
                lends.append("%s        for array in %s { builder = builder.lend(%s, array); }" % (pad, arg, c_lit(s["name"])))
            elif spec["optional"]:
                formals.append("%s: Option<ArrayRef<'a>>" % arg)
                lends.append("%s        if let Some(array) = %s { builder = builder.lend(%s, array); }" % (
                    pad, arg, c_lit(s["name"])))
            else:
                formals.append("%s: impl Into<ArrayRef<'a>>" % arg)
                lends.append("%s        builder = builder.lend(%s, %s.into());" % (pad, c_lit(s["name"]), arg))
        values = [s["name"] for s in o["signature"] if not plan.object_spec(o, s["name"])[0]]
        kind = types[o["makes"]]
        out += doc("Its construction: the arrays here, %s by name with [`ObjectBuilder::with`], then "
                   "[`ObjectBuilder::build`]." % ", ".join("`%s`" % v for v in values), pad + "    ")
        out += ["%s    pub fn builder%s(%s) -> ObjectBuilder<'a, %s<'a>> {" % (pad, "" if made else "<'a>", ", ".join(formals),
                                                                              kind),
                "%s        let mut builder = ObjectBuilder::new(&%s);" % (pad, cells[o["name"]])] + lends + [
                "%s        builder" % pad, "%s    }" % pad]
        methods = []
        if made:
            for m in o["kind"]["methods"]:
                f = m["function"]
                ident = "at" if m["name"] == "__call__" else rust_ident(m["name"], where)
                const = inner.take("M_%s_%s" % (name_rule.plain("rust", o["name"]).upper(), ident.upper()),
                                   "%s's %s" % (o["name"], m["name"]))
                own_values = [a for a in m["own"] if not a["array"]]
                got = split(f, set(m["held"]) | {a["argument"] for a in m["own"]})
                methods.append("%sstatic %s: ObjectMethod = ObjectMethod { %s };" % (pad, const, ", ".join([
                    "name: %s" % rust_str(ident), "cell: %s" % cell(f), "arrays: %s" % got[0], "values: %s" % got[1],
                    "own: &[%s]" % ", ".join("OwnValue { name: %s, target: %s, falls: %s }" % (
                        c_lit(a["name"]), c_lit(a["argument"]), "true" if a["held"] else "false") for a in own_values),
                    "answers: %s" % ("true" if m["answers"] else "false"), "sets: %s" % rules(m["sets"]),
                    "keeps: %s" % words([k for k, _ in m["keeps"]]),
                    "numbers: %s" % words([k for k, value in m["keeps"] if value]),
                    "replaces: %s" % words([a["argument"] for a in m["own"] if a["replaces"]]),
                    "drops: %s" % words(m["drops"])])))
                answer = "%s<'a>" % types[m["answers"]] if m["answers"] else "Outputs"
                out += [""] + doc("%s With what the object holds%s%s: run it with `.call()`." % (
                    plan.body_doc(f["doc"]).rstrip(".") + ".", ", its own %s by name" % ", ".join(
                        "`%s`" % a["name"] for a in own_values) if own_values else "",
                    "; it answers another [`%s`]%s" % (types[m["answers"]], ", the changed one: this one stays as it is"
                                                       if m["in_place"] else "") if m["answers"] else ""), pad + "    ")
                several = {a["name"] for a in f["arrays"] if a.get("or_array")}  # (one array, or `Coordinates`)
                own = [(rust_ident(a["name"], where), a["argument"]) for a in m["own"] if a["array"]]
                out += ["%s    pub fn %s(%s) -> MethodCall<'a, %s> {" % (pad, ident, ", ".join(
                            ["&self"] + ["%s: impl %s" % (arg, "crate::objects::Points<'a>" if target in several else
                                                          "Into<ArrayRef<'a>>") for arg, target in own]), answer),
                        "%s        MethodCall::new(&%s, &self.0)%s" % (pad, const, "".join(
                            (".lend_all(%s, %s.points())" if target in several else ".lend(%s, %s.into())") % (
                                c_lit(target), arg) for arg, target in own)), "%s    }" % pad]
        out += ["%s}" % pad] + methods + [""]
        if made:
            out += object_operators_rs(o, typ, pad, where)
    return out + ["%s}" % ind, ""]


def object_operators_rs(o, typ, pad, where):
    """lane w813: the array an object is where a function takes one, and the reference's operators (StateSpace's), over
    references, each its method run: `(&a * &b)?`."""
    out = []
    stands = plan.object_stands_for(o)
    if stands:  # (the schema's "stands_for")
        out += ["%simpl<'a> From<&'a %s<'_>> for ArrayRef<'a> {" % (pad, typ),
                "%s    fn from(object: &'a %s<'_>) -> Self {" % (pad, typ),
                "%s        object.0.given(%s)" % (pad, c_lit(stands)), "%s    }" % pad, "%s}" % pad, ""]
    traits = {"*": ("Mul", "mul"), "+": ("Add", "add"), "-": ("Sub", "sub"), "/": ("Div", "div")}
    for symbol, forms in sorted((o["kind"].get("operators") or {}).items()):
        trait, verb = traits[symbol]

        def method(form):
            return "M_%s_%s" % (name_rule.plain("rust", o["name"]).upper(), rust_ident(forms[form], where).upper())

        def operator(head, takes, body, verb=verb):
            return ["%simpl<'a> std::ops::%s {" % (pad, head),
                    "%s    type Output = crate::runtime::Result<%s<'a>>;" % (pad, typ),
                    "%s    fn %s(self%s) -> Self::Output {" % (pad, verb, takes), "%s        %s" % (pad, body),
                    "%s    }" % pad, "%s}" % pad, ""]
        if forms.get("object"):
            operand = ", ".join("(%s, %s)" % (c_lit(a), c_lit(b)) for a, b in o["kind"]["operand"].items())
            out += operator("%s<&'a %s<'a>> for &'a %s<'a>" % (trait, typ, typ), ", other: &'a %s<'a>" % typ,
                            "MethodCall::new(&%s, &self.0).lend_held(&other.0, &[%s]).call()" % (method("object"), operand))
        given = "".join(".lend(%s, k)" % c_lit(a["argument"]) for m in o["kind"]["methods"]
                        if m["name"] == forms.get("value", forms.get("reflected")) for a in m["own"])
        if forms.get("value"):
            out += operator("%s<ArrayRef<'a>> for &'a %s<'a>" % (trait, typ), ", k: ArrayRef<'a>",
                            "MethodCall::new(&%s, &self.0)%s.call()" % (method("value"), given))
        if forms.get("reflected"):
            out += operator("%s<&'a %s<'a>> for ArrayRef<'a>" % (trait, typ), ", other: &'a %s<'a>" % typ,
                            "MethodCall::new(&%s, &other.0)%s.call()" % (method("reflected"), given.replace("k)", "self)")))
        if forms.get("alone"):
            out += operator("Neg for &'a %s<'a>" % typ, "", "MethodCall::new(&%s, &self.0).call()" % method("alone"),
                            "neg")
    return out


#: lane w885: (the type of the class whose method calls the library's functions, that method), [] for a manifest without
#: one (set by functions_text)
SESSION = []


def functions_text(plans):
    plans = _plans_of(plans)
    functions, left = rust_functions(plans)
    SESSION[:] = next(([type_ident(e["name"], "estimator"), rust_ident(m["public"], "method")]
                       for e in plans["estimators"] for m in e["methods"] if m["calls_functions"]), [])
    OBJECT_ANSWERS.clear()
    OBJECT_ANSWERS.update(plan.object_answers(functions))
    FROZEN_LAWS.clear()
    FROZEN_LAWS.update(plan.frozen_laws(functions))
    BODIES.clear()
    BODIES.update(plan.method_bodies(functions))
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
            "// one generated form for every call builder: `impl<'a> F<'a>` names the borrow of every input, also where",
            "// one could be elided (as estimators.rs)",
            "#![allow(clippy::needless_lifetimes)]",
            ""]
    # audit w682d: the arrays each function WRITES (the manifest's "inplace"), by path, for runtime.rs `call_function`
    # (the call by path), which refuses a shared ArrayRef (FunctionArray::Read) for one of them before the core is
    # reached; the generated wrappers below take an ArrayMut there, so they never read it. Searched once per call by path
    written = [(f["path"], [a["name"] for a in f["arrays"] if a.get("inplace")]) for f in plans["functions"]]
    out += ["/// The arrays each function writes in place, by path (the manifest's \"inplace\"): `call_function` by path",
            "/// refuses a shared `ArrayRef` for one of them (it takes an `ArrayMut` there, as the wrappers below do).",
            "pub(crate) static WRITTEN_ARRAYS: &[(&str, &[&str])] = &["]
    out += ["    (%s, &[%s])," % (rust_str(p), ", ".join(rust_str(k) for k in keys)) for p, keys in written if keys]
    out += ["];", ""]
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
                     "why": "Why it has no lane (empty when it has one).",
                     # lane verify-cover2
                     "covered": "How many verify lanes execute it (its own, and every lane that makes or calls it).",
                     "covered_by": "The verify lanes that execute it, joined by \", \" (empty: none)."}


def verify_rust(verify, top_level):
    """ABI 12 (lane CORE-VERIFY): `functions::verify(tamper)` and `functions::verify_coverage()`, from the manifest's
    "verify" tables: one call each (src/runtime.rs `verify_columns`: the C call, the core holding its process lock, the RESULT's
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
           "const VERIFY_TAMPER: i64 = %d;" % verify["tamper"],
           "/// The lane word of every verify test (the manifest's `verify_all`).",
           "const VERIFY_ALL: i64 = %d;" % verify["all"], "",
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
              "/// recorded reference yet, so it is not verified. [`verify_test`] runs one lane by name."]),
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
        test = verify["test"]
        flags = "0" if coverage else "if tamper { VERIFY_TAMPER } else { 0 }"
        if coverage:
            out += doc
            out += ["pub fn %s() -> crate::Result<Vec<%s>> {" % (func, struct), "    let lane = VERIFY_ALL;"]
        else:
            # `verify(tamper)` keeps its signature (no caller breaks); the optional verify test (the manifest's
            # verify_test) is the separate entry `verify_test(tamper, test)`; both run the one body `verify_rows`
            out += doc
            out += ["pub fn verify(tamper: bool) -> crate::Result<Vec<%s>> {" % struct,
                    "    verify_rows(tamper, VERIFY_ALL)", "}", "",
                    "/// [`verify`] of one lane: `%s` names it (an estimator's class name or a function's path); an" % test,
                    "/// unknown name is refused in the core's words.",
                    "pub fn verify_test(tamper: bool, %s: &str) -> crate::Result<Vec<%s>> {" % (test, struct),
                    "    verify_rows(tamper, crate::runtime::verify_lane(%s)?)" % test, "}", "",
                    "fn verify_rows(tamper: bool, lane: i64) -> crate::Result<Vec<%s>> {" % struct]
        out += ["    let columns = crate::runtime::verify_columns(%s, %s, lane, &[%s])?;" % (
                    "true" if coverage else "false", flags, ", ".join("c%s" % rust_str(n) for n, _ in fields))]
        first = None
        for k, (name, kind) in enumerate(fields):
            reader = "verify_texts" if kind == "text" else "verify_ints"
            # (lane w17-core: column 0 as `first()`, clippy get_first in cpc1-0092 rust.log)
            out.append("    let c%d = %s(%s);" % (k, reader, "columns.first()" if k == 0 else "columns.get(%d)" % k))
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


#: what the forms test's typed cases call, recorded as the wrappers are written (estimator_rs, function_rs)
FORMS = {"functions": {}, "estimators": {}, "cells": {}}  # ("cells": every function's static by path, a body's too)

#: where the forms test's typed entries go
FORMS_OUT = "rust/mojolearn/tests/stub_forms_typed.rs"


def _rs_value(ty, kind, value):
    """The Rust expression of a case's value for an argument of Rust type `ty`."""
    if kind == "estimator":
        return "&state"
    plain = {"int": str(int(value)) if kind == "int" else "", "float": repr(float(value)) if kind == "float" else "",
             "bool": ("true" if value else "false") if kind == "bool" else "", "str": rust_str(value) if kind == "str"
             else ""}[kind]
    if ty in ("i64", "f64", "bool", "&str", "&'a str"):
        return plain
    if ty.startswith("Option<"):
        return "Some(%s)" % plain
    return {"int": "Value::Int(%s)", "float": "Value::Float(%s)", "bool": "Value::Bool(%s)",
            "str": "Value::Text(%s.to_owned())"}[kind] % plain


def _rs_array(rank, offset, ty=""):
    # (expected_calls.json "array_data": array k is sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k)
    # lane w682b: an argument the core writes (its type an ArrayMut, function_rs) is lent a mutable buffer of the same
    # values (`&mut [..]`, a temporary that lives to the end of the call's statement), so the record's sums are equal
    values = [1.0 + offset, 2.0 + offset, 3.0 + offset, 4.0 + offset][:4 if rank == 2 else 3]
    writes = "ArrayMut" in ty
    literal = "&%s[%s]" % ("mut " if writes else "", ", ".join(("%.1ff64" if k == 0 else "%.1f") % v
                                                                 for k, v in enumerate(values)))
    return "%s::new(%s, %s).unwrap()" % ("mojolearn::ArrayMut" if writes else "ArrayRef", literal,
                                         "&[2, 2]" if rank == 2 else "&[3]")


def forms_typed_rs(plans):
    """THE TYPED ENTRIES OF THE FORMS TEST (rust/mojolearn/tests/stub_forms_typed.rs): one generated function and one
    generated builder per distinct signature shape (plan.forms_cases, of what this template wrote: FORMS), each called
    with plain values over the stub library and its record (stub.last) checked. One test, the cases in order (the
    stub's record is one per process)."""
    cases = plan.forms_cases(plans, lambda c: c["path"] in FORMS["functions"],
                             lambda c: c["name"] in FORMS["estimators"], language=LANG)
    state = FORMS["estimators"].get(plan.FORMS_STATE_CLASS)
    out = ["// SPDX-License-Identifier: Apache-2.0", "//", "// " + GENERATED, "//",
           "// THE TYPED ENTRIES OF THE FORMS TEST (tools/ops/adapter_forms.sh): ONE generated function and ONE generated",
           "// builder per distinct signature shape of the schema (tools/ops/adapter_templates/plan.py forms_cases), each",
           "// called with plain values over the stub library, which answers these functions by their real paths and",
           "// computes nothing; its record of the call (stub.last) shows the name, the arrays in order with their ranks,",
           "// shapes and sums, and each value's kind and value.",
           "//", '//     RUSTFLAGS="--cfg mojolearn_stub_forms" cargo test --test stub_forms_typed',
           "#![allow(unexpected_cfgs)]", "#![cfg(mojolearn_stub_forms)]", "#![allow(unused_imports)]", "",
           "use mojolearn::{call_function, ArrayRef, FunctionOutput, Value};", "",
           "fn record_last() -> String {",
           '    match call_function("stub.last", &[], &[]).unwrap().get("call") {',
           "        Some(FunctionOutput::Text(t)) => t.clone(),",
           '        other => panic!("stub.last answered {other:?}"),', "    }", "}", "",
           "fn check(name: &str, record: &str, expect: &[(&str, &[&str])]) {",
           "    // every expected line by its head (the arrays by name: their order is no meaning, expected_calls.json)",
           "    let lines: Vec<&str> = record.lines().collect();",
           "    for (head, parts) in expect {",
           "        let at = lines.iter().position(|l| l == head || l.starts_with(&format!(\"{head} \")))",
           "            .unwrap_or_else(|| panic!(\"{name}: no line {head:?} in the record:\\n{record}\"));",
           "        for p in parts.iter() {",
           "            assert!(lines[at].contains(p), \"{name}: {:?} lacks {p:?}\", lines[at]);", "        }",
           "    }", "}", "",
           "#[test]", "fn stub_forms_typed_entries() {"]

    def expect_rs(expect):
        return "&[%s]" % ", ".join("(%s, &[%s] as &[&str])" % (rust_str(h), ", ".join(rust_str(p) for p in parts))
                                   for h, parts in expect)

    if state is not None:
        out.append("    let state = mojolearn::%s::builder().build().unwrap();" % state["type"])
    for c in cases["functions"]:
        r = FORMS["functions"][c["path"]]
        sent = {n: rank for n, _form, rank in c["arrays"]}
        values = {n: (k, v) for n, k, v, _req in c["values"]}
        required_cores = [core for _a, _t, core in r["required"]]
        if (any(k == "estimator" for _n, k, _v, _req in c["values"]) and state is None) or any(
                core not in sent and core not in values for core in required_cores) or any(
                n not in required_cores and n not in r["optional"] for n, _k, _v, _req in c["values"]):
            # a case the builder cannot make as the expected call gives it: a gap, named by gen_adapters.py
            forms_expect.GAPS.append((LANG, "function", c["path"]))
            continue
        args = []
        for arg, ty, core in r["required"]:
            args.append(_rs_array(sent[core], c["offsets"][core], ty) if core in sent
                        else _rs_value(ty, *values[core]))
        chain = []
        for n, k, v, req in c["values"]:
            if n in required_cores:
                continue
            method, ty = r["optional"][n]
            chain.append(".%s(%s)" % (method, _rs_value(ty, k, v)))
        for n, form, rank in c["arrays"]:
            if form == "keyword" and n in r["optional"]:
                chain.append(".%s(%s)" % (r["optional"][n][0], _rs_array(rank, c["offsets"][n],
                                                                          r["optional"][n][1])))
        module = "::".join(["functions"] + (r["module"].split(".") if r["module"] else []))
        out += ["    mojolearn::%s::%s(%s)%s.call().unwrap_or_else(|e| panic!(\"%s: {e}\"));" % (
                    module, r["ident"], ", ".join(args), "".join(chain), c["path"]),
                "    check(%s, &record_last(), %s);" % (rust_str(c["path"]), expect_rs(c["expect"]))]
        if not c["session"] or not SESSION:
            continue
        # lane w885: the same builder run in a session, a tensor for each array
        args = ["mojolearn::SessionTensor(x)" if core in sent else _rs_value(ty, *values[core])
                for _arg, ty, core in r["required"]]
        chain = [".%s(%s)" % (r["optional"][n][0], _rs_value(r["optional"][n][1], k, v))
                 for n, k, v, _req in c["values"] if n not in required_cores]
        chain += [".%s(mojolearn::SessionTensor(x))" % r["optional"][n][0] for n, form, _rank in c["arrays"]
                  if form == "keyword" and n in r["optional"]]
        name = rust_str(c["path"] + " in a session")
        out += ["    {", "        let s = mojolearn::%s::builder().build().unwrap();" % SESSION[0],
                "        let x = s.tensor(ArrayRef::new(&[1.0f64, 2.0], &[2]).unwrap(), &mojolearn::Options::new()).unwrap();",
                "        let _ = x;",
                "        mojolearn::%s::%s(%s)%s.call_in(&s).unwrap_or_else(|e| panic!(\"%s: {e}\"));" % (
                    module, r["ident"], ", ".join(args), "".join(chain), c["path"]),
                "        check(%s, &record_last(), %s);" % (name, expect_rs(c["session"])), "    }"]
    out += session_script_rs(cases["session_calls"], expect_rs)
    for c in cases["estimators"]:
        r = FORMS["estimators"][c["name"]]
        chain = []
        for n, k, v, _req in c["values"]:
            if n in r["setters"]:
                ident, ty = r["setters"][n]
                chain.append(".%s(%s)" % (ident, _rs_value(ty, k, v)))
            else:
                chain.append(".set(%s, %s)" % (rust_str(n), _rs_value("impl Into<Value>", k, v)))
        out += ["    let made = mojolearn::%s::builder()%s.build().unwrap_or_else(|e| panic!(\"%s: {e}\"));" % (
                    r["type"], "".join(chain), c["name"]),
                "    check(%s, &record_last(), %s);" % (rust_str(c["name"]), expect_rs(c["expect"])),
                "    drop(made);"]
    for core, r in FORMS["estimators"].items():
        if not r.get("varargs") or state is None:
            continue
        # lane w664 (the manifest's class-level "varargs", `varargs_rs`): the slice of references makes the SAME C call
        # as the list set by name (one estimator list of the same two handles): the two records are equal
        ctor, key = r["varargs"]
        out += ["    {",
                "        let a_ = mojolearn::%s::builder().build().unwrap();" % state["type"],
                "        let b_ = mojolearn::%s::builder().build().unwrap();" % state["type"],
                "        let items_ = [mojolearn::Nested::from(AsRef::<mojolearn::Estimator>::as_ref(&a_)),",
                "                      mojolearn::Nested::from(AsRef::<mojolearn::Estimator>::as_ref(&b_))];",
                "        let listed = mojolearn::%s::builder().set(%s, Value::estimators(&items_)).build().unwrap();" % (
                    r["type"], rust_str(key)),
                "        let first = record_last();",
                "        let varied = mojolearn::%s::%s(&[&a_, &b_]).build().unwrap();" % (r["type"], ctor),
                "        let second = record_last();",
                "        assert!(first.contains(\"kind=ESTIMATOR_LIST\") && second == first, "
                "\"%s varargs: the records differ:\\n{first}\\n{second}\");" % core,
                "        drop(listed);", "        drop(varied);", "    }"]
    if state is not None:
        out.append("    drop(state);")
    out += ["}", ""]
    return "\n".join(out)


def session_script_rs(script, expect_rs):
    """lane w897: the session's script (expected_calls.json "session_calls") as this language writes it."""
    if script is None or script["class"] not in FORMS["estimators"] or not SESSION:
        return []
    r, ids = FORMS["estimators"][script["class"]], script["ids"]
    chain = ""
    for v in script["values"]:
        if v["name"] in r["setters"]:
            ident, ty = r["setters"][v["name"]]
            chain += ".%s(%s)" % (ident, _rs_value(ty, v["kind"], v["value"]))
        else:
            chain += ".set(%s, %s)" % (rust_str(v["name"]), _rs_value("impl Into<Value>", v["kind"], v["value"]))

    def checked(name, expect):
        return "        check(%s, &record_last(), %s);" % (rust_str(name), expect_rs(expect))

    out = ["    {", "        // an estimator in a session",
           "        let s = mojolearn::%s::builder().build().unwrap();" % SESSION[0],
           "        let x = s.tensor(ArrayRef::new(&[1.0f64, 2.0], &[2]).unwrap(), &mojolearn::Options::new()).unwrap();",
           "        let x = mojolearn::SessionTensor(x);",
           "        let mut est = s.make(mojolearn::%s::builder()%s).unwrap();" % (r["type"], chain),
           checked("made", script["made"])]
    out += ["        assert!(!record_last().contains(\"t%s,\"));" % n for n in script["absent"]]
    out += ["        assert_eq!(est.fit([x]).unwrap().state, Some(%d));" % ids["fitted"], checked("fit", script["fit"]),
            "        assert_eq!(est.transform([x]).unwrap().tensors, [%d]);" % ids["transform"],
            checked("transform", script["transform"]),
            "        assert_eq!(est.fit_transform([x]).unwrap().tensors, [%d]);" % ids["fit_transform"],
            checked("fit_transform", script["fit_transform"]),
            "        assert_eq!(est.attribute(%s).unwrap().tensors, [%d]);" % (rust_str(script["attribute"]),
                                                                                ids["attribute"]),
            checked("read", script["read"]),
            "        let refused = est.%s([x]).unwrap_err().to_string();" % script["refused"]["member"],
            "        assert!(refused.contains(%s), \"{refused}\");" % rust_str(script["refused"]["words"]),
            "        // PLANTED: a call that lost its keywords does not pass the check above",
            "        s.make(mojolearn::%s::builder()).unwrap();" % r["type"], "        let lost = record_last();",
            "        assert!(std::panic::catch_unwind(move || check(\"planted\", &lost, %s)).is_err());" % (
                expect_rs(script["made"])), "    }"]

    def built(path, args):
        f = FORMS["functions"][path]
        module = "::".join(module_path(path.rpartition(".")[0], path)) or "functions"
        return "mojolearn::%s::%s(%s).call_in(&s).unwrap()" % (module, f["ident"], ", ".join(args))

    one, several = script["array"], script["several"]
    if one is not None and one["path"] in FORMS["functions"] and len(FORMS["functions"][one["path"]]["required"]) == 1:
        out += ["    {", "        // an array of the caller's in a session",
                "        let s = mojolearn::%s::builder().build().unwrap();" % SESSION[0],
                "        let data = %s;" % rs_array(one["data"]),
                "        let _ = %s;" % built(one["path"], ["ArrayRef::new(&data, &[%d]).unwrap()" % len(one["data"])]),
                checked("an array", one["expect"]), "    }"]
    if several is not None and several["path"] in FORMS["functions"]:
        out += ["    {", "        // several outputs in a session",
                "        let s = mojolearn::%s::builder().build().unwrap();" % SESSION[0],
                "        let x = mojolearn::SessionTensor(1);", "        let answer = %s;" % built(several["path"], ["x", "x"])]
        out += ["        assert_eq!((answer.tensors[%d], answer.get(%s)), (%d, Some(%d)));" % (k, rust_str(n), ids[n], ids[n])
                for k, n in enumerate(several["leading"] + several["more"])] + ["    }"]
    return out


def rs_array(values):
    return "[%s]" % ", ".join("%rf64" % float(v) for v in values)


RS_ELEM = {"F32": "f32", "F64": "f64", "I32": "i32", "I64": "i64"}


def _rs_number(v, dtype):
    return str(int(v)) if dtype in ("I32", "I64") else repr(float(v))


def _rs_case_value(kind, value):
    return {"int": "Value::Int(%d)" % int(value) if kind == "int" else "",
            "float": "Value::Float(%s)" % repr(float(value)) if kind == "float" else "",
            "bool": "Value::Bool(%s)" % ("true" if value else "false") if kind == "bool" else "",
            "str": "Value::Text(%s.to_owned())" % rust_str(value) if kind == "str" else ""}[kind]


CROSS_LANGUAGE_RS = r'''use mojolearn::{call_function, ArrayData, ArrayRef, DlpackTensor, Estimator, FunctionArray, FunctionOutput, MatrixView,
                NdArray, Options, Output, Outputs, PackedText, Params, Target, Value, View};

fn line(name: &str, part: &str, text: &str) {
    println!("XLANG\t{name}\t{part}\t{text}");
}

fn refused(name: &str, part: &str, text: &str) {
    let one: Vec<&str> = text.split_whitespace().collect();
    line(name, part, &format!("REFUSED\t{}", one.join(" ")));
}

/// the JSON text of a function's "value" output (one TEXT value, or its bytes: the same text)
fn text_of(o: &Outputs) -> Result<String, String> {
    match o.get("value") {
        Some(FunctionOutput::Text(t)) => Ok(t.clone()),
        Some(FunctionOutput::Texts(t)) => Ok(t.join("")),
        Some(FunctionOutput::Array(a)) => match a.data() {
            ArrayData::U8(bytes) => Ok(String::from_utf8_lossy(bytes).trim_end_matches('\0').to_owned()),
            other => Err(format!("the value output is not text: {other:?}")),
        },
        other => Err(format!("the value output is not text: {other:?}")),
    }
}

/// One answer as this program holds it: the rank-2 view handed to digest, its dtype word and rows x cols
struct Answer<'a> {
    array: ArrayRef<'a>,
    dtype: &'static str,
    rows: usize,
    cols: usize,
}

/// THE DIGEST of one answer: the core's function digest, ONE call; the line names the dtype and rows x cols handed over
fn digest(name: &str, part: &str, answer: Answer<'_>) {
    let Answer { array, dtype, rows, cols } = answer;
    match call_function("digest", &[("value", array.into())], &[]) {
        Ok(o) => match text_of(&o) {
            Ok(t) => line(name, part, &format!("{t}\t{dtype}\t{rows}x{cols}")),
            Err(t) => refused(name, part, &t),
        },
        Err(e) => refused(name, part, e.text()),
    }
}

/// (lane w669) THE DIGEST of a list of str (a text column's answer): handed to digest as that list, a PackedText (the
/// core's text digest, the same in every language); the line's dtype word TEXT and rows x cols its count x 1
fn digest_texts(name: &str, part: &str, values: &[String]) {
    let packed = match PackedText::new(values) {
        Ok(p) => p,
        Err(e) => return refused(name, part, e.text()),
    };
    match call_function("digest", &[("value", ArrayRef::from(&packed).into())], &[]) {
        Ok(o) => match text_of(&o) {
            Ok(t) => line(name, part, &format!("{t}\tTEXT\t{}x1", values.len())),
            Err(t) => refused(name, part, &t),
        },
        Err(e) => refused(name, part, e.text()),
    }
}

/// THE ANSWER'S FORM (every language's rule, adapter_templates/cross_language.py): rank 2, rows x cols (a vector n x 1)
fn shaped<'a, T: mojolearn::Element>(data: &'a [T], rows: usize, cols: usize, dtype: &'static str)
                                     -> Result<Answer<'a>, String> {
    let array = ArrayRef::new(data, &[rows, cols]).map_err(|e| e.text().to_owned())?;
    Ok(Answer { array, dtype, rows, cols })
}

fn output_ref(o: &Output) -> Result<Answer<'_>, String> {
    match o {
        Output::F32(m) => shaped(m.as_slice(), m.rows(), m.cols(), "F32"),
        Output::F64(m) => shaped(m.as_slice(), m.rows(), m.cols(), "F64"),
        Output::I32(m) => shaped(m.as_slice(), m.rows(), m.cols(), "I32"),
        Output::I64(m) => shaped(m.as_slice(), m.rows(), m.cols(), "I64"),
        _ => Err("the answer is not one dense array".to_owned()),
    }
}

fn nd_ref(a: &NdArray) -> Result<Answer<'_>, String> {
    let s = a.shape();
    if s.len() > 2 {
        return Err(format!("the output is of rank {} (the test digests rank 2 at most)", s.len()));
    }
    let rows = if s.is_empty() { 1 } else { s[0] };
    let cols = if s.len() == 2 { s[1] } else { 1 };
    match a.data() {
        ArrayData::F32(v) => shaped(v.as_slice(), rows, cols, "F32"),
        ArrayData::F64(v) => shaped(v.as_slice(), rows, cols, "F64"),
        ArrayData::I32(v) => shaped(v.as_slice(), rows, cols, "I32"),
        ArrayData::I64(v) => shaped(v.as_slice(), rows, cols, "I64"),
        ArrayData::U8(_) => Err("the output is bytes, not one dense array".to_owned()),
    }
}

#[allow(clippy::too_many_arguments)]
// `steps` 0: X is rows x cols; t > 0: X is of rank 3, rows x t x (cols / t), the same row-major values (lane w620c:
// View::sequences, passed as one rank-3 strided descriptor)
fn estimator(run: &mut usize, name: &str, class: &str, params: Params, fit: bool, x: &[f32], rows: usize, cols: usize,
             steps: usize, labels: Option<&[i32]>, targets: Option<&[f32]>, method: Option<&str>) {
    *run += 1;
    let first = if fit { "state" } else { method.unwrap_or("state") };
    let mut est = match Estimator::new(class, &params) {
        Ok(e) => e,
        Err(e) => return refused(name, first, e.text()),
    };
    let made: mojolearn::Result<View<'_>> = if steps > 0 {
        View::sequences(x, rows, steps, cols / steps)
    } else {
        MatrixView::new(x, rows, cols).map(View::from)
    };
    let xv = match made {
        Ok(v) => v,
        Err(e) => return refused(name, first, e.text()),
    };
    let options = Options::new();
    if fit {
        // the labels as int32 numbers, handed as given (the core encodes them); the targets as float32 numbers
        let y = match (labels, targets) {
            (Some(l), _) => Some(Target::Numeric(MatrixView::vector(l).into())),
            (None, Some(t)) => Some(Target::Numeric(MatrixView::vector(t).into())),
            (None, None) => None,
        };
        if let Err(e) = est.fit(xv, y, &options) {
            return refused(name, "state", e.text());
        }
        match est.digest() {
            Ok(d) => line(name, "state", &d),
            Err(e) => refused(name, "state", e.text()),
        }
    }
    if let Some(m) = method {
        match est.call(m, xv, None, &options) {
            Ok(o) => match output_ref(&o) {
                Ok(a) => digest(name, m, a),
                Err(t) => refused(name, m, &t),
            },
            Err(e) => refused(name, m, e.text()),
        }
    }
}

/// lane w646b (the attribute kind): one field of an attribute's answer digested: an array as it is, a number as a
/// 1 x 1 array of the field's declared dtype
fn field_answer(name: &str, part: &str, value: &FunctionOutput, dtype: &str) {
    let answer = match value {
        FunctionOutput::Array(a) => nd_ref(a),
        FunctionOutput::Scalar(v) => {
            match dtype {
                "I64" => { let w = [*v as i64]; return match shaped(&w, 1, 1, "I64") { Ok(r) => digest(name, part, r), Err(t) => refused(name, part, &t) }; }
                "I32" => { let w = [*v as i32]; return match shaped(&w, 1, 1, "I32") { Ok(r) => digest(name, part, r), Err(t) => refused(name, part, &t) }; }
                "F32" => { let w = [*v as f32]; return match shaped(&w, 1, 1, "F32") { Ok(r) => digest(name, part, r), Err(t) => refused(name, part, &t) }; }
                _ => { let w = [*v]; return match shaped(&w, 1, 1, "F64") { Ok(r) => digest(name, part, r), Err(t) => refused(name, part, &t) }; }
            }
        }
        other => Err(format!("the field is {other:?}, not a number or an array")),
    };
    match answer {
        Ok(r) => digest(name, part, r),
        Err(t) => refused(name, part, &t),
    }
}

#[allow(clippy::too_many_arguments)]
/// lane w646b (the attribute kind): made and fitted as an estimator case, then the attribute read by name
/// (Estimator::present, the core's one attribute answer: a dense attribute its value, a composed one a Map of its
/// fields by Python name), each listed field (field, part, declared dtype) digested
fn attribute(run: &mut usize, name: &str, class: &str, params: Params, x: &[f32], rows: usize, cols: usize,
             steps: usize, labels: Option<&[i32]>, targets: Option<&[f32]>, attr: &str,
             fields: &[(&str, &str, &str)]) {
    *run += 1;
    let mut est = match Estimator::new(class, &params) {
        Ok(e) => e,
        Err(e) => return refused(name, "state", e.text()),
    };
    let made: mojolearn::Result<View<'_>> = if steps > 0 {
        View::sequences(x, rows, steps, cols / steps)
    } else {
        MatrixView::new(x, rows, cols).map(View::from)
    };
    let xv = match made {
        Ok(v) => v,
        Err(e) => return refused(name, "state", e.text()),
    };
    let options = Options::new();
    let y = match (labels, targets) {
        (Some(l), _) => Some(Target::Numeric(MatrixView::vector(l).into())),
        (None, Some(t)) => Some(Target::Numeric(MatrixView::vector(t).into())),
        (None, None) => None,
    };
    if let Err(e) = est.fit(xv, y, &options) {
        return refused(name, "state", e.text());
    }
    match est.digest() {
        Ok(d) => line(name, "state", &d),
        Err(e) => return refused(name, "state", e.text()),
    }
    let first = fields.first().map(|f| f.1).unwrap_or(attr);
    let value = match est.present(attr) {
        Ok(r) => match r.into_value() {
            Some(v) => v,
            None => return refused(name, first, "the attribute hands out fitted states, not a value"),
        },
        Err(e) => return refused(name, first, e.text()),
    };
    for &(field, part, dtype) in fields {
        if field == attr {
            field_answer(name, part, &value, dtype);
            continue;
        }
        match &value {
            FunctionOutput::Map(o) => match o.get(field) {
                Some(v) => field_answer(name, part, v, dtype),
                None => refused(name, part, &format!("the attribute's answer has no field {field}")),
            },
            other => refused(name, part, &format!("the attribute is {other:?}, not fields by name")),
        }
    }
}

fn function(run: &mut usize, name: &str, path: &str, output: &str, arrays: &[(&str, FunctionArray<'_>)], values: &[(&str, Value)]) {
    *run += 1;
    match call_function(path, arrays, values) {
        Ok(o) => match o.get(output) {
            Some(FunctionOutput::Array(a)) => match nd_ref(a) {
                Ok(r) => digest(name, output, r),
                Err(t) => refused(name, output, &t),
            },
            other => refused(name, output, &format!("the output {output} is {other:?}, not an array")),
        },
        Err(e) => refused(name, output, e.text()),
    }
}

// lane w691 (the CPU DLPack element, cross_language.py `_dlpack_case`): each array LENT as a kDLCPU tensor by the core
// (DlpackTensor::lend), given as itself (the direct form, as_array) to the same call; every tensor dropped (its deleter,
// once) when this returns. A lend the core refuses is the case's REFUSED line.
fn dlpack_function(run: &mut usize, name: &str, path: &str, output: &str, arrays: &[(&str, ArrayRef<'_>)],
                   values: &[(&str, Value)]) {
    let mut lent: Vec<(&str, DlpackTensor<'_>)> = Vec::with_capacity(arrays.len());
    for (key, a) in arrays {
        // (lane w691a: a safe fn; each tensor borrows its case array, all dropped at the end of this function)
        match DlpackTensor::lend(a, false) {
            Ok(t) => lent.push((*key, t)),
            Err(e) => {
                *run += 1;
                refused(name, output, e.text());
                return;
            }
        }
    }
    // (audit w682d: call_function by path takes a FunctionArray; a lent tensor is read, never written)
    let direct: Vec<(&str, FunctionArray<'_>)> =
        lent.iter().map(|(k, t)| (*k, FunctionArray::Read(t.as_array()))).collect();
    function(run, name, path, output, &direct, values);
}

fn main() {
    match call_function("runtime_report", &[], &[]) {
        Ok(o) => match text_of(&o) {
            Ok(t) => println!("INSTALL_CHECK report {t}"),
            Err(t) => {
                println!("INSTALL_CHECK error: {t}");
                std::process::exit(1);
            }
        },
        Err(e) => {
            println!("INSTALL_CHECK error: {}", e.text());
            std::process::exit(1);
        }
    }
    let mut run = 0usize;
'''


def cross_language_rs(plans):
    """THE RUST CASE RUNNER of the one-time cross-language identity test (rust/cross_language/main.rs;
    adapter_templates/cross_language.py: the cases and the lines printed). Run only by that test, as the install check's
    program of tools/ops/install_checks.sh's rust unit (INSTALL_PROGRAM=cross_language): a fresh Cargo project over the
    packed crates. Estimators and functions through the crate's dynamic forms (Estimator::new, fit, call,
    call_function: what the generated builders and wrappers call); every digest is the core's (digest, the function
    digest)."""
    cases = cross_language.cases(plans)
    # lane w682b: the arrays each function writes (the manifest's "inplace"), lent mutably below
    written = {f["path"]: {a["name"] for a in f["arrays"] if a.get("inplace")} for f in _plans_of(plans)["functions"]}
    out = ["// SPDX-License-Identifier: Apache-2.0", "//", "// " + GENERATED, "//"] + cross_language.notice("//") + [
        "//", "// The Rust case runner of the cross-language identity test (docs/verification/CROSS_LANGUAGE_ONCE.md):",
        "// every case of tools/ops/cross_language_cases.txt through the installed crates; one line per digest.",
        "// Serial by nature: one case after another over one library load."]
    out += CROSS_LANGUAGE_RS.split("\n")
    for k, c in enumerate(cases):
        if c["kind"] in ("estimator", "attribute"):
            rows, cols, xdata = c["x"]
            body = ["        let mut p = Params::new();"]
            body += ["        p.set(%s, %s);" % (rust_str(n), _rs_case_value(kind, v)) for n, kind, v in c["values"]]
            body.append("        let x: [f32; %d] = [%s];" % (len(xdata), ", ".join(_rs_number(v, "F32") for v in xdata)))
            labels, targets = "None", "None"
            if c["y"] is not None:
                form, data = c["y"]
                dtype = "I32" if form == "labels" else "F32"
                body.append("        let y: [%s; %d] = [%s];" % (RS_ELEM[dtype], len(data),
                                                                 ", ".join(_rs_number(v, dtype) for v in data)))
                labels, targets = ("Some(&y[..])", "None") if form == "labels" else ("None", "Some(&y[..])")
            if c["kind"] == "attribute":
                # lane w646b (the attribute kind): `attribute` above, (field, part, declared dtype) per field
                fields = ", ".join("(%s, %s, %s)" % (rust_str(f), rust_str(cross_language.attribute_part(
                    c["attribute"], f)), rust_str(d)) for f, d in zip(c["attribute_fields"], c["attribute_dtypes"]))
                body.append("        attribute(&mut run, %s, %s, p, &x, %d, %d, %d, %s, %s, %s, &[%s]);" % (
                    rust_str(c["case"]), rust_str(c["estimator"]), rows, cols, c.get("x_steps", 0), labels, targets,
                    rust_str(c["attribute"]), fields))
            else:
                body.append("        estimator(&mut run, %s, %s, p, %s, &x, %d, %d, %d, %s, %s, %s);" % (
                    rust_str(c["case"]), rust_str(c["estimator"]), "true" if c["fit"] else "false", rows, cols,
                    c.get("x_steps", 0), labels, targets,
                    "Some(%s)" % rust_str(c["method"]) if c["method"] else "None"))
        else:
            body = []
            refs = []
            for j, (key, dtype, shape, data, _pos) in enumerate(c["arrays"]):
                # lane w682b: an array the function WRITES (the manifest's "inplace") is a mutable local lent as an
                # ArrayMut (audit w682d: the call by path takes a FunctionArray, Write for it, Read for every other:
                # runtime.rs `call_function` refuses a Read where the function writes); was a shared borrow of an
                # immutable local, which the core then wrote
                writes = key in written.get(c["path"], ())
                body.append("        let %sa%d: [%s; %d] = [%s];" % ("mut " if writes else "", j, RS_ELEM[dtype],
                                                                    len(data),
                                                                    ", ".join(_rs_number(v, dtype) for v in data)))
                shown = ", ".join(str(s) for s in shape)
                # (lane w701: a DLPack case's arrays are plain ArrayRefs: `dlpack_function` lends each as a tensor and
                # makes the FunctionArray itself; such a case writes none)
                refs.append(("(%s, ArrayRef::new(&a%d, &[%s]).expect(\"the case's shape\"))" if c.get("dlpack") else
                             "(%s, FunctionArray::Write(mojolearn::ArrayMut::new(&mut a%d, &[%s]).expect(\"the "
                             "case's shape\")))" if writes else
                             "(%s, FunctionArray::Read(ArrayRef::new(&a%d, &[%s]).expect(\"the case's shape\")))")
                            % (rust_str(key), j, shown))
            values = ["(%s, %s)" % (rust_str(n), _rs_case_value(kind, v)) for n, kind, v in c["values"]]
            # (lane w691: the CPU DLPack element, `dlpack_function` above: the same arrays lent as tensors)
            body.append("        %s(&mut run, %s, %s, %s, &[%s], &[%s]);" % (
                "dlpack_function" if c.get("dlpack") else "function",
                rust_str(c["case"]), rust_str(c["path"]), rust_str(c["output_name"]), ", ".join(refs),
                ", ".join(values)))
        out += ["    // %s" % c["case"], "    {"] + body + ["    }"]
    out += _xl_states_rs(plans)
    out += ['    println!("XLANG_END\\t{run}");', "}", ""]
    return "\n".join(out)


def _xl_states_rs(plans):
    """(lane w651) The state cases of the cross-language test (cross_language.state_cases) in the Rust runner, as a Rust
    user writes them: `SingleCellData::builder().build()?`, `data.set(ArrayRef, None, ..., &Options::new()
    .keyword("slot", ..).keyword("key", ..))`, the generated `write_h5ad(path, &data).call()` and `let back =
    read_h5ad(path).call()?` (the container it returns), `back.get(..)?.array("data")`; `import_model(source).call()?`,
    its run on the input by name and the first item of its per-output list. The names are the ones this template wrote
    (FORMS); the h5ad file goes in a directory of the runner's own, removed after."""
    states = cross_language.state_cases(plans)
    if not states:
        return []
    methods = {e["name"]: {m["name"]: m for m in e["methods"]} for e in plans["estimators"]}
    fns = FORMS["functions"]
    # (lane w658: the orchestrator's generator run printed "CROSS_LANGUAGE GAP state_h5ad_round_trip: the Rust adapter
    # writes no write_h5ad, read_h5ad or SingleCellData": the check read FORMS["estimators"], the forms test's table of
    # SETTERS, which a class with no parameter (SingleCellData()) never enters, while the crate wrote the struct. The
    # classes are now the structs estimators_text WROTE (STATE_TYPES: the type read_h5ad's call returns, one_state_type)
    # with the plain build (`builder().build()`), and their methods the ones estimator_rs WROTE (METHODS_WRITTEN))
    plain = {e["name"] for e in plans["estimators"] if not (e.get("construct_with") or e.get("construct_input"))}

    def written(cls, names, built):
        # (`built`: the runner makes it with builder().build(), the plain build)
        return cls in STATE_TYPES and (cls in plain or not built) and all(
            n in METHODS_WRITTEN.get(cls, ()) for n in names)

    def fn(path, given):
        # the generated function by its module and name, its required arguments by core name (a `&str` one as the
        # text, any other as a Value), then `.call()`
        r = fns[path]
        module = "::".join(["functions"] + (r["module"].split(".") if r["module"] else []))
        args = []
        for _arg, ty, core in r["required"]:
            text, value = given[core]
            args.append(text if ty.strip().startswith("&str") else value)
        return "mojolearn::%s::%s(%s).call()" % (module, r["ident"], ", ".join(args))

    out = ["    // (lane w651) the state cases' own temporary directory (the h5ad round trip writes its file there)",
           "    let dir = std::env::temp_dir().join(format!(\"xlang_state_{}\", std::process::id()));",
           "    let made = std::fs::create_dir_all(&dir).is_ok();"]
    for c in states:
        out.append("    // %s" % c["case"])
        if c["form"] == "h5ad":
            if any(p not in fns for p in ("adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad",
                                          "adapters.single_cell.run")) or \
                    not written("SingleCellData", ("set", "get"), True):
                cross_language.GAPS.append((c["case"], "the Rust adapter writes no write_h5ad, read_h5ad, "
                                                       "adapters.single_cell.run or SingleCellData"))
                continue
            n_arrays = len(methods["SingleCellData"]["set"].get("arrays") or [])
            parts = c["elements"]
            body = ["    {", "        run += 1;"]
            for j, (_slot, _key, dtype, _rows, _cols, data, _part) in enumerate(parts):
                if dtype == cross_language.TEXT_DTYPE:
                    # (lane w669) the text element: Rust's own list of str, packed once (PackedText) at its set
                    body.append("        let e%d: [&str; %d] = [%s];" % (j, len(data),
                                                                       ", ".join(rust_str(v) for v in data)))
                    continue
                body.append("        let e%d: [%s; %d] = [%s];" % (j, RS_ELEM[dtype], len(data),
                                                                  ", ".join(_rs_number(v, dtype) for v in data)))
            body += ["        let path = dir.join(%s).to_string_lossy().into_owned();" % rust_str(c["file"]),
                     "        let made_back = (|| -> mojolearn::Result<mojolearn::%s> {" % STATE_TYPES["SingleCellData"],
                     "            let data = mojolearn::%s::builder().build()?;" % STATE_TYPES["SingleCellData"]]
            for j, (slot, key, dtype, rows, cols, _data, _part) in enumerate(parts):
                given = ("ArrayRef::from(&PackedText::new(&e%d)?)" % j if dtype == cross_language.TEXT_DTYPE
                         else "ArrayRef::new(&e%d, &[%d, %d])?" % (j, rows, cols))
                body.append("            data.set(%s, %s&Options::new().keyword(\"slot\", %s)"
                            ".keyword(\"key\", %s))?;" % (given, "None, " * (n_arrays - 1), rust_str(slot),
                                                          rust_str(key)))
            # (lane w657a) one workflow step run by the core on the container (its outputs written into it)
            step, step_arguments = rust_str(c["step"]["function"]), rust_str(c["step"]["arguments"])
            body += ["            %s?;" % fn("adapters.single_cell.run", {
                "function": (step, "Value::Text(%s.to_owned())" % step),
                "arguments": (step_arguments, "Value::Text(%s.to_owned())" % step_arguments),
                "container": ("&data", "&data")})]
            body += ["            %s?;" % fn("adapters.h5ad.write_h5ad", {"filepath": ("&path", "path.as_str()"),
                                                                       "adata": ("&data", "&data")}),
                     "            %s" % fn("adapters.h5ad.read_h5ad", {"path": ("&path", "path.as_str()")}),
                     "        })();",
                     "        let _ = std::fs::remove_file(&path);",
                     "        match made_back {",
                     "            Ok(back) => {"]
            for slot, key, dtype, _rows, _cols, _data, part in parts:
                if dtype == cross_language.TEXT_DTYPE:
                    # (lane w669) the text element's answer: Rust's list of str (Outputs::texts), digested as that list
                    body += ["                match back.get(&Options::new().keyword(\"slot\", %s).keyword(\"key\", %s)) {"
                             % (rust_str(slot), rust_str(key)),
                             "                    Ok(o) => match o.texts(%s) {" % rust_str(c["get_output"]),
                             "                        Some(t) => digest_texts(%s, %s, t)," % (rust_str(c["case"]),
                                                                                         rust_str(part)),
                             "                        None => refused(%s, %s, \"get answered no %s list of str\")," % (
                                 rust_str(c["case"]), rust_str(part), c["get_output"]),
                             "                    },",
                             "                    Err(e) => refused(%s, %s, e.text())," % (rust_str(c["case"]),
                                                                                        rust_str(part)),
                             "                }"]
                    continue
                body += ["                match back.get(&Options::new().keyword(\"slot\", %s).keyword(\"key\", %s)) {"
                         % (rust_str(slot), rust_str(key)),
                         "                    Ok(o) => match o.array(%s).map(nd_ref) {" % rust_str(c["get_output"]),
                         "                        Some(Ok(a)) => digest(%s, %s, a)," % (rust_str(c["case"]), rust_str(part)),
                         "                        Some(Err(t)) => refused(%s, %s, &t)," % (rust_str(c["case"]),
                                                                                         rust_str(part)),
                         "                        None => refused(%s, %s, \"get answered no %s array\")," % (
                             rust_str(c["case"]), rust_str(part), c["get_output"]),
                         "                    },",
                         "                    Err(e) => refused(%s, %s, e.text())," % (rust_str(c["case"]),
                                                                                    rust_str(part)),
                         "                }"]
            body += ["            }", "            Err(e) => {"]
            body += ["                refused(%s, %s, if made { e.text() } else { \"no temporary directory\" });" % (
                rust_str(c["case"]), rust_str(p[6])) for p in parts]
            body += ["            }", "        }", "    }"]
            out += body
        else:
            # (lane w658: and the ImportedProgram struct with its run, which import_model's call returns: STATE_TYPES)
            if "import_model" not in fns or not written("ImportedProgram", ("run",), False):
                cross_language.GAPS.append((c["case"], "the Rust adapter writes no import_model or ImportedProgram "
                                                       "run"))
                continue
            src = c["source"]
            out += ["    {", "        run += 1;"]
            # (lane w705b) every input of the model, by its name
            for j, (_key, dtype, shape, data) in enumerate(c["inputs"]):
                out.append("        let x%d = vec![%sf32; %d];" % (j, repr(float(c["fill"])),
                                                                  cross_language.input_count(shape))
                           if data is None else
                           "        let x%d: [%s; %d] = [%s];" % (j, RS_ELEM[dtype], len(data),
                                                                 ", ".join(_rs_number(v, dtype) for v in data)))
            out += ["        let answered = (|| -> mojolearn::Result<Outputs> {",
                    "            let program = %s?;" % fn("import_model", {"source": (rust_str(src),
                                                                                "Value::Text(%s.to_owned())" % rust_str(src))}),
                    "            program.run(&[%s], &Options::new())" % ", ".join(
                        "(%s, ArrayRef::new(&x%d, &[%s])?)" % (rust_str(i[0]), j, ", ".join(str(s) for s in i[2]))
                        for j, i in enumerate(c["inputs"])),
                    "        })();",
                    "        match answered {",
                    "            Ok(o) => match o.list(%s).and_then(|items| items.get(%d)) {" % (rust_str(c["list"]),
                                                                                              c["index"]),
                    "                Some(FunctionOutput::Array(a)) => match nd_ref(a) {",
                    "                    Ok(r) => digest(%s, %s, r)," % (rust_str(c["case"]), rust_str(c["output"])),
                    "                    Err(t) => refused(%s, %s, &t)," % (rust_str(c["case"]), rust_str(c["output"])),
                    "                },",
                    "                other => refused(%s, %s, &format!(\"the run's output is {other:?}\"))," % (
                        rust_str(c["case"]), rust_str(c["output"])),
                    "            },",
                    "            Err(e) => refused(%s, %s, e.text())," % (rust_str(c["case"]), rust_str(c["output"])),
                    "        }", "    }"]
    return out + ["    let _ = std::fs::remove_dir(&dir);"]


def render(manifest, conformance, function_conformance=None):
    """The five files (the four of the crate and the forms test's typed entries). `function_conformance` is
    conformance.cases' X records, handed over by tools/ops/gen_adapters.py, read by plan.build_plans only. The manifest
    is read once (plan.build_plans); everything below renders plans."""
    plan.manifest_facts_check(manifest)  # a manifest without the core's facts is refused in words (plan.MANIFEST_FACTS)
    plans = plan.build_plans(manifest, conformance, function_conformance)
    FORMS["functions"].clear()
    FORMS["cells"].clear()
    FORMS["estimators"].clear()
    out = {SYS_OUT: sys_text(plans["words"]),
           EST_OUT: estimators_text(plans),
           FN_OUT: functions_text(plans),
           CONST_OUT: constants_text(plans)}
    for path in (EST_OUT, FN_OUT):
        no_unused_parameters(path, out[path])
    out[FORMS_OUT] = forms_typed_rs(plans)
    out[cross_language.RUNNERS["rust"]] = cross_language_rs(plans)  # the one-time cross-language identity test's
    return out


# ---- the catalog's view of an operation (adapter_templates/views.py) -----------------------------------------------

#: what holds for every Rust operation (views.WORDS): data for the catalog and the language's page
VIEW = {
    "import": "use mojolearn::{MatrixView, Value};",
    "arrays": {
        "dense": "a MatrixView::new(&data, rows, cols)? over a slice of f32, f64, i32 or i64, a &Matrix, or, for a vector, a "
                 "slice or a &Vec; borrowed, never copied by the crate",
        "sparse": "a &mojolearn::SparseMatrix", "table": "a &mojolearn::Table", "text": "a &mojolearn::PackedText",
        "absent": "its setter not called"},
    "settings": "by a setter of the parameter's own name: KMeans::builder().n_clusters(3).build()? of a model, and between a "
                "function's arrays and its .call()?; a method's weights and keywords by its _with form: "
                "model.fit_with(x, &Options::new().sample_weight(w).keyword(\"name\", value))?; one not set takes the default",
    "answers": "a method's one array is a Matrix<T> and its one number a number; a function answers Outputs, read by name with "
               "get(\"name\")",
    "errors": "every call returns mojolearn::Result; the Error's text is the library's message, its kind() the class "
              "(ErrorKind::ValueError, TypeError, ...), its code() the stable code (INVALID_ARGUMENT, NOT_FITTED, ...) and "
              "field(\"argument\") the argument it is about; warnings() lists the warnings, whose details() says what each is",
    "lifetime": "the model frees its native memory when it is dropped, or now by release(); input arrays are borrowed for "
                "the call, and an array the model keeps is borrowed for the model's life (the type says so)",
    "function_lifetime": "arrays are borrowed for the call; the answer owns its memory",
    "comment": "// %s", "make": "%s", "run": "%s;", "keep": "let answer = %s;",
}
#: a typed setter's row of a builder (`setters!`): its Rust name and the core's name of the parameter
_VIEW_SETTER = re.compile(r'^(?:.*\] | +)(\w+)\(.*\) c"([^"\n]+)" => \|value\|', re.M)
_VIEW_FN = r"^ *pub fn (\w+)(?:<[^\n(]*>)?\("


def view_entries(plans):
    """The catalog entries this crate offers (views.entries). The two whole files are written first, once: the crate's
    names (the `_upper` and trailing `_` of a taken one) are given in the files' order, and FORMS holds them."""
    for table in FORMS.values():
        table.clear()
    estimators, left = rust_offered(plans)
    functions, functions_left = rust_functions(plans)
    texts = {"estimators": estimators_text(plans), "functions": functions_text(plans)}
    texts["cells"] = {hit.group(1): hit.start() for hit in
                      re.finditer(r'FunctionCell::(?:new|formed)\(c"([^"\n]+)"', texts["functions"])}
    texts["structs"] = set(STRUCT_NAMES)
    out = views.entries(plans, {e["name"]: e for e in estimators}, {f["path"]: f for f in functions},
                        left + functions_left, plan.method_bodies(functions), views.object_rows(functions))
    return [dict(entry, texts=texts) for entry in out]


def _view_signature(found):
    return "%s%s) %s" % (found["match"].group(0).strip(), found["arguments"], found["after"].rstrip("{").strip())


def _view_answer(found):
    """The type a declaration answers: what follows its "->"."""
    return found["after"].rstrip("{").strip().replace("-> ", "", 1)


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS), its declarations read from the text the writers above give."""
    p, where, texts = entry["plan"], "rust_template: %s" % entry["path"], entry["texts"]
    if entry["kind"] == "object":
        text = texts["functions"]

        def written(o):
            # the `impl` block of the object's type, in its module's `objects` (whose rows come first)
            typ = type_ident(o["name"], where) if o["name"][:1].isupper() else camel(o["name"], where)
            at = text.find('ObjectRow { name: "%s.%s"' % (o["module"], o["name"]))
            at = text.find("impl<'a> %s<'a> {" % typ if o["makes"] == o["name"] else "impl %s {" % typ, at) if at >= 0 else -1
            if at < 0:
                return typ, None
            return typ, text[at:text.find("\n" + " " * (at - text.rfind("\n", 0, at) - 1) + "}", at)]
        (typ, own), (_kind, kind) = written(p), written(entry["class"])
        if own is None or kind is None:
            return None  # (functions_text leaves the objects out with their reason)
        found = views.head(where, own, r"^ *pub fn builder(?:<[^\n(]*>)?\(")
        given = ["None" if a["type"].startswith("Option<") else a["name"] for a in (
            views.argument(x, "colon") for x in views.split(found["arguments"], angle=True))]
        methods = []
        for m in entry["class"]["kind"]["methods"]:
            ident = "at" if m["name"] == "__call__" else rust_ident(m["name"], where)
            said = views.head("%s.%s" % (where, m["name"]), kind, r"^ *pub fn %s(?:<[^\n(]*>)?\(" % re.escape(ident))
            methods.append((m["name"], "model.%s(%s).call()?" % (ident, views.required_call(
                said["arguments"], "colon", angle=True, skip=("&self",))), _view_signature(said), _view_answer(said)))
        spelled = "::".join(("mojolearn", "functions") + module_path(p["module"], where) + ("objects", typ))
        return views.object_view(entry, VIEW["import"],
                                 "let model = %s::builder(%s).build()?;" % (spelled, ", ".join(given)),
                                 _view_signature(found), methods)
    if entry["kind"] == "function":
        made = FORMS["functions"].get(p["path"])
        if made is None:
            return None  # (functions_text leaves it out, with its reason)
        end = texts["cells"][p["path"]]
        start = texts["functions"].rfind("pub fn %s<'a>(" % made["ident"], 0, end)
        text = texts["functions"][start:end]
        found = views.head(where, text, _VIEW_FN)
        answer = views.heads(text, r"^ *pub fn call\(")
        spelled = "::".join(("mojolearn", "functions") + module_path(p["module"], where) + (made["ident"],))
        setters = {core: name for core, (name, _ty) in made["optional"].items()}
        needs = "".join(".%s(%s)" % (setters[n], setters[n]) for n in views.function_needs(p) if n in setters)
        return views.view(entry, VIEW["import"],
                          calls={"call": "%s(%s)%s.call()?" % (spelled, ", ".join(r[0] for r in made["required"]), needs)},
                          signatures={"call": _view_signature(found)},
                          returns={"call": _view_answer(answer[0]) if answer else "Result<Outputs>"},
                          renamed={core: name for core, name in setters.items() if name != core})
    if p["constructs"]:
        cls, method = p["constructs"]
        at = texts["estimators"].find("/// Python's `%s.%s(...)`: " % (cls, method))
        if at < 0:
            return None  # (estimators_text leaves it out, with its reason)
        found = views.head(where, texts["estimators"][at:at + 20000], _VIEW_FN)
        given = "".join(".with(%s, %s)" % (rust_str(q["name"]), rust_ident(q["name"], where)) for q in p["params"]
                        if q["required"])
        return views.view(entry, "use mojolearn::%s;" % rust_type(cls, where),
                          "let mut model = mojolearn::%s::%s(mojolearn::Params::new()%s)?;" % (
                              rust_type(cls, where), found["match"].group(1), given),
                          signatures={"construct": _view_signature(found)})
    if p["name"] not in texts["structs"]:
        return None  # (estimators_text leaves it out, with its reason)
    name = rust_type(p["name"], where)
    text = "\n".join(estimator_rs(p))
    setters = {core: ident for ident, core in _VIEW_SETTER.findall(text)}
    builds = views.heads(text, r"^    pub fn build(?:<[^\n(]*>)?\(")
    arguments = views.required_call(builds[0]["arguments"], "colon", angle=True, skip=("self",)) if builds else ""
    built = "".join(".%s(%s)" % (setters[q["name"]], rust_ident(q["name"], where)) for q in p["params"]
                    if q["required"] and q["name"] in setters)
    signatures = {"construct": "%s::builder() -> %sBuilder; %s" % (name, name, _view_signature(builds[0]) if builds else
                                                                  "pub fn build(self) -> Result<%s>" % name)}
    calls, returns, missing = {}, {}, []
    taken = Names(name, LANGUAGE_WORDS, struct_helpers(p))
    shown = {m["name"]: public for public, m in views.shown_methods(p, [m for m, _k, _d in p["rust_methods"]])}
    for m, kind, detail in p["rust_methods"]:
        if m["constructor_fit"]:
            continue
        try:
            lazy = iterated_rs(p, m)
            lines = lazy_rs(m, lazy, taken) if lazy else method_rs(p, m, kind, detail, "CELL", taken)
        except (TemplateError, KeyError) as why:
            missing.append(views.limitation(m["name"], str(why)))
            continue
        if m["name"] not in shown:
            continue  # (the adapter's own call: named, so that the names after it are the file's)
        public = shown[m["name"]]
        written = views.heads(lines, _VIEW_FN)
        if not written:
            raise views.NoDeclaration("%s.%s: the template wrote no method" % (where, public))
        first = written[0]
        ident = first["match"].group(1)
        given = views.split(views.required_call(first["arguments"], "colon", angle=True, skip=("&self", "&mut self", "&'a self")))
        # (the form that also takes the weights and the keywords, beside it: a value the core requires goes there, or in the
        # Options the method itself takes)
        with_ = [h for h in written if h is not first and h["match"].group(1) == variant_name(ident, "_with")]
        named = [q["name"] for q in m["params"] if views.needed(m, q["name"])
                 and rust_ident(q["name"], where).rstrip("_") not in {a.rstrip("_") for a in given}]
        options = "&mojolearn::Options::new()" + "".join(".keyword(%s, %s)" % (rust_str(n), rust_ident(n, where)) for n in named)
        said = ident
        if named and with_:
            said, given = with_[0]["match"].group(1), given + ["options"]
        calls[public] = "model.%s(%s)?" % (said, ", ".join(options if a == "options" else a for a in given))
        signatures[public] = "; ".join(_view_signature(h) for h in [first] + with_)
        returns[public] = _view_answer(first)
    return views.view(entry, "use mojolearn::{MatrixView, %s};" % name,
                      "let mut model = %s::builder()%s.build(%s)?;" % (name, built, arguments), calls, signatures, returns,
                      {core: ident for core, ident in setters.items() if ident != core}, missing)


class UnusedParameter(Exception):
    """A generated Rust function names a parameter its body never reads (audit fix-cpp-args, 2026-12-10: the conformal
    fit took x_train and y_train and sent only fit_params_arrays). rustc only WARNS of an unused variable and a default
    cargo build does not fail on a warning, so generation FAILS here, naming the function and the parameter. A
    parameter named `_x` is Rust's own "unused on purpose" and is not reported. Not a Refused (nothing catches it)."""


#: a Rust string literal (b"", c"" prefixes stay outside it, as identifiers' letters) or a char / byte literal of ONE
#: character (a lifetime `'a` or `'_` has no closing quote right after it, so it is not a literal)
_RS_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.)|[^\'\\\n])\'')
#: a format macro's inline capture inside a literal (`format!("{n}")`, `{x:?}`): a use of `n` / `x`
_RS_CAPTURE = re.compile(r"\{([A-Za-z_]\w*)(?::[^{}]*)?\}")
#: the head of a function: visibility and qualifiers, `fn`, its name, its generics, its opening parenthesis
_RS_FN_HEAD = re.compile(r"\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:const|async|unsafe|extern(?:\s+\"[^\"]*\")?)\s+)*fn\s+"
                         r"([A-Za-z_]\w*)\s*")


def _rs_code_only(line):
    """`line` as code: its literals emptied (a format capture inside one kept as a use), its // and one-line /* */
    comments removed. One scan from the left."""
    out, k, n = [], 0, len(line)
    while k < n:
        two = line[k:k + 2]
        if two == "//":
            break
        if two == "/*":
            end = line.find("*/", k + 2)
            out.append(" ")
            k = n if end < 0 else end + 2
            continue
        if line[k] in "\"'":
            lit = _RS_LITERAL.match(line, k)
            if lit:
                caps = _RS_CAPTURE.findall(lit.group(0)) if line[k] == '"' else []
                out.append(line[k] * 2 + "".join(" %s " % c for c in caps))
                k = lit.end()
                continue
        out.append(line[k])
        k += 1
    return "".join(out)


def _rs_closing(text, start, opening, closing):
    """The index of the bracket closing the one at text[start], or -1 when it does not close in `text`."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == opening:
            depth += 1
        elif text[k] == closing:
            depth -= 1
            if depth == 0:
                return k
    return -1


def _rs_parameter_names(params):
    """The named parameters of a Rust parameter list's text (code only): `self` in any form, a pattern that is not a
    plain name and a `_name` give none; `mut x: T` gives x."""
    flat = params.replace("->", "  ").replace("::", "  ")
    parts, depth, cur = [], 0, ""
    for ch in flat:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    names = []
    for part in parts:
        if ":" not in part:
            continue  # (the receiver: self, &self, &mut self, mut self, &'a self)
        found = re.fullmatch(r"\s*(?:mut\s+)?([A-Za-z_]\w*)\s*", part.split(":", 1)[0])
        if found and found.group(1) not in ("self", "_") and not found.group(1).startswith("_"):
            names.append(found.group(1))
    return names


def unused_parameters(text):
    """Every (line number, function, parameter) of `text`'s function definitions whose body never names a parameter
    of its own, read from the emitted text itself: a definition is one line holding `fn`, its name and its whole
    parameter list (a head whose list does not close on its line FAILS: the scan must see every function); its body
    runs from the `{` after the list to its matching `}`. Literals and comments are not uses (a format capture is)."""
    lines = text.split("\n")
    code = [_rs_code_only(line) for line in lines]
    found = []
    i = 0
    # (one pass over the emitted lines, at generation: a body found is skipped whole, so the scan is serial by nature)
    while i < len(lines):
        line = code[i]
        head = _RS_FN_HEAD.match(line)
        if head is None:
            i += 1
            continue
        k = head.end()
        if line[k:k + 1] == "<":
            # (the generics: <'a>, <T: Into<Value>>; "->" is no closing bracket)
            k = _rs_closing(line.replace("->", "  "), k, "<", ">") + 1
            k = line.find("(", k) if k > 0 else -1
        if k < 0 or line[k:k + 1] != "(":
            raise UnusedParameter("rust_template: line %d: cannot read the parameter list of fn %s" % (
                i + 1, head.group(1)))
        close = _rs_closing(line, k, "(", ")")
        if close < 0:
            raise UnusedParameter("rust_template: line %d: fn %s's parameter list does not close on its line; the "
                                  "unused-parameter scan reads one-line heads only" % (i + 1, head.group(1)))
        rest = line[close + 1:]
        brace = rest.find("{")
        if brace < 0 or ";" in rest[:brace]:
            i += 1  # (a declaration without a body: a trait's or an extern block's)
            continue
        body, depth, j, segment = "", 0, i, rest[brace:]
        while True:
            for q, ch in enumerate(segment):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        body += segment[:q + 1]
                        break
            else:
                body += segment + "\n"
                j += 1
                if j >= len(lines):
                    break
                segment = code[j]
                continue
            break
        for name in _rs_parameter_names(line[k + 1:close]):
            if not re.search(r"\b%s\b" % re.escape(name), body):
                found.append((i + 1, head.group(1), name))
        i = j + 1
    return found


def no_unused_parameters(path, text):
    """`text` when no function it defines names a parameter its body does not use; else generation FAILS
    (UnusedParameter), naming each one."""
    unused = unused_parameters(text)
    if unused:
        raise UnusedParameter("rust_template: %s: %d named parameter(s) the generated body never sends: %s. Send each "
                              "under its core name, or name it `_x` with the reason Python ignores it" % (
                                  path, len(unused), "; ".join("line %d %s(... %s ...)" % u for u in unused[:20])))
    return text
