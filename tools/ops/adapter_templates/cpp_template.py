# SPDX-License-Identifier: Apache-2.0
"""THE C++ TEMPLATE (tools/ops/gen_adapters.py --lang cpp; lane A-CPP, 2026-12-06).

Writes, from capi/mojolearn_api.json and capi/tests/conformance.json:

    cpp/include/mojolearn/estimators.hpp     one class per offered estimator over the runtime's Model: its Params struct
                                             (one std::optional field per Python parameter, in the Python signature's
                                             order; a field left unset is not sent, so the core's default applies), its
                                             methods (fit, predict, transform, score, ...: the operation, inputs and
                                             output words from the manifest) and one accessor per fitted attribute
    cpp/include/mojolearn/functions.hpp      one inline function per public function in its module's namespace
                                             (mojolearn::metrics::r2_score), with a <name>_params struct
    cpp/include/mojolearn/constants.hpp      the public constants, typed, in their modules' namespaces
    cpp/tests/conformance_generated.hpp      the conformance cases as C++ data (cpp/tests/conformance.cpp replays
                                             them), every offered method's manifest words (the runner checks the
                                             core answers the same) and the function cases of
                                             capi/tests/function_conformance.json, inline (`render(...,
                                             function_conformance=)`, gen_adapters.py; the runner replays them)

POSITIONAL ORDER (lane A2-CPP, from the manifest's per-method "positional", lane P3-W1B): a generated fit, partial_fit,
fit output or score takes its array arguments in Python's positional order (X, y, then the rest: KMeans.fit(X, y,
sample_weight)). A name the order holds that the method does not take as an input (Python's ignored y=None of a fit
without y) is an UNNAMED parameter with a default: accepted as Python accepts it, never passed. A rows method (predict,
transform, ...) takes X only (plus its Output overload): its optional y is Python's ignored y and a second Input
parameter would make `transform(X, out)` ambiguous with the Output form.

OUTPUT SIZES are the core's (mojolearn_member_outputs, the two-call protocol): nothing here writes a width or a rows
rule; a query method (predict_log_proba) and a fit output (KMeans.fit_transform) are offered and the core answers their
size for each call, or refuses in its words.

TEXT LABELS: a classifier's y (fit, score) takes numbers or text (std::vector<std::string>, mojolearn::TextLabels: the
runtime packs them once; the core encodes them); each labels method (role class_codes of an estimator whose fit takes
labels) also gets `<method>_text` returning the texts of a model fitted on text labels (the runtime's index lookup
through classes_text()).

The runtime is hand-written and generic: cpp/include/mojolearn/mojolearn.hpp (header-only C++17). What this template
knows is C++'s IDIOM only: how a manifest name becomes a C++ name (the rule below), how a value type is documented, and
which C++ type an output or an attribute is returned as. No default, choice, check or storage location is written here
or in the generated code: every value travels to the core, which refuses in Python's words.

THE NAME RULE (one rule; a collision is refused by the generator, never resolved silently): an estimator is the C++
class of its Python class name (KMeans); a parameter, method, attribute, function or constant keeps its Python name; a
public module "models.config" is the namespace mojolearn::models::config (a top-level function or constant is in
namespace mojolearn); every name passes through names.ident("cpp", ...), the one name rule of every adapter (lane
adapter-names, `cpp_name`): a dotted name's parts joined by "_" (SmallByteLanguageModelTrainer.parameter_registry ->
SmallByteLanguageModelTrainer_parameter_registry), any other non-identifier character "_", a digit first led by "n", a
run of underscores one (C++ reserves "__"), "_X" led by "n", and a C++ keyword, alternative token or standard macro
with a trailing underscore (class -> class_, NULL -> NULL_); a renamed definition's docs give its core name.
Refused in words: a macro name of the C API (MOJOLEARN_*), or two names that meet in one scope (in
a class: its methods, its attribute accessors and the runtime Model's members; in a
namespace: its classes, functions, `<function>_params` structs, constants and sub-namespaces, and the runtime's names).

WHAT IS OFFERED: what tools/ops/adapter_templates/plan.py offers (the same set as every language), PLUS what the C++
runtime passes since ABI 10 (lane A3-CPP, `cpp_method_reason` / `cpp_estimator_reason`: methods whose outputs are a
RESULT, read by name as mojolearn::Outputs (a splitter's split, radius_neighbors, get_n_splits, a RESULT fit); two array
outputs sized by the core (kneighbors, PLS transform); methods and fits without X (a tree's get_depth, a label
transformer's fit(y), a forecaster's fit(y)); an X of rank 3; a partial fit's `classes`; a transform's y; the Python
protocol methods as size() / items() / at(ind); attributes of a run-time shape (AnyArray) and handle-valued ones (new
models)), less what C++ has no form for (`method_form`, `attribute_form`, `function_reason`), each left-out item listed
with its reason in the generated file's header (rule zero: never dropped silently). Every class also gets
`python_class` and a constructor from a state the core minted (detail::Adopted: clone<Cls>(), mojolearn::load<Cls>).

ABI 11 (lane W2-GEN, sub-lane T-CR; every manifest key read with .get() and a default, so an older manifest renders as
before): the call forms of offer.call_form ("result": every output of a several-output, keyword-sized or X-less method
read from the RESULT by name, as mojolearn::Outputs in the outputs' order; "names": get_feature_names_out as
std::vector<std::string>); a method's public name (offer.public_name); the keywords Python takes by position
(offer.positional_keywords) and the array-valued keyword inputs (offer.KEYWORD_INPUTS: exog, lengths, classes) as
`const Value &` arguments, borrowed for the call (detail::Named); "result_object" (a struct of the attribute reads
the method returns, Python's DecomposeResult), "compose" attributes (a struct of reads), "none" attributes
(mojolearn::none_t), "dtype_from_block" attributes (read as stored), "state" attributes (models of ITS class, read by
mojolearn_estimator_class); "construct_input": "data" (a constructor taking the data, which fits); "kwargs" (a
Params field `kwargs` passed through by name); "model_file" / "model_format" (has_model_file, file_format: a class
without a model file has no mojolearn::load and no save(path)); the protocol "call" as operator(); a function
parameter's "dst_of" (out=: a `const Output *`), array lists ("list" / "named"); the top-level "package_version".
What C++ cannot express is LEFT with its reason (never a raise).

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (plan.build_plans) and this
module reads only plans: the shared reason and method rule, call forms, positional order as stated, held / delivered
arrays, attribute answers, named constructors and fills are the plan's; C++'s own form rule (`method_form`) reads
method plans. The helpers a test hands a manifest (estimators_hpp, functions_hpp, conformance_hpp, method_form) plan it
first.
"""
import json
import math
import re

from adapter_templates import names as name_rule
from adapter_templates import plan


def _plans_of(x):
    """The plans: `x` itself, or the plans of a manifest (a test hands the helpers a manifest)."""
    return x if "words" in x else plan.build_plans(x)


def _method_of(m):
    """A method plan, or the plan of a manifest method (a test hands one over)."""
    return m if "call_form_known" in m else plan.method_plan(m)

LANG = "cpp"
HEAD = "// GENERATED by tools/ops/gen_adapters.py --lang cpp from capi/mojolearn_api.json; do not edit."
OUT_ESTIMATORS = "cpp/include/mojolearn/estimators.hpp"
OUT_FUNCTIONS = "cpp/include/mojolearn/functions.hpp"
OUT_CONSTANTS = "cpp/include/mojolearn/constants.hpp"
OUT_CONFORMANCE = "cpp/tests/conformance_generated.hpp"


class Refused(Exception):
    """The manifest asks for something this template cannot express (rule zero): the generator stops with the words."""


# ---- names ----------------------------------------------------------------------------------------------------------

# C++23 keywords and alternative tokens, and the macros the standard headers (and GNU modes: unix, linux) may define:
# the words are names.py's (lane adapter-names: one table per language, in one module); a name equal to one takes a
# trailing underscore (names.ident)
CPP_KEYWORDS = name_rule.RESERVED["cpp"]
MACRO_NAMES = name_rule.CPP_MACROS
# The runtime's names in namespace mojolearn (cpp/include/mojolearn/mojolearn.hpp), and its two inner namespaces
RUNTIME_NAMES = {
    "Layout", "none_t", "none", "Special", "drop_step", "passthrough_step", "Error", "Matrix", "MatrixView", "Model", "Keywords",
    "Input", "Output", "Nested", "Value", "GridDict", "Grid", "Warning", "WarningHandler", "set_warning_handler",
    "Estimator", "Column", "column", "AnyArray", "Outputs", "TextLabels", "SavedModel", "detail", "generated",
    # lane A3-CPP (ABI 10): the sparse X, the model files
    "SparseMatrix", "load", "load_bytes", "model_format",
    # lane forms-a: a function container output's item (contract K3 (c), kept this wave), the CSR record type
    "Item", "SparseResult",
    # lane adapters-thin (THE CORE FORMS): the one nested reader's value; an answer read a window at a time
    "NestedValue", "Windows",
    # lane forms-c: THE TABLE X (mojolearn.hpp)
    "Table", "TableColumn"}
# The runtime Model's public and protected members: a generated method or accessor of the same name would hide them
MODEL_MEMBERS = {
    "valid", "handle", "family", "estimator", "reset", "fitted_digest", "warnings", "classes_text", "attribute",
    # pass 3 wave 1 (W1C-GEN): the runtime methods the new C entries give (lane A3-CPP: now the runtime's)
    "training_digest", "numeric_mode_used", "vendor_used", "save", "load", "clone", "attribute_shape", "result",
    "scalar_attribute", "integer_attribute", "texts_attribute", "text_attribute", "list_attribute", "flag_attribute",
    "bytes_attribute", "save", "restore", "create", "rebind", "grid_value", "fit_with", "fit_output", "call_rows",
    "call_into", "call_scalar", "call_labels", "Params", "Model",
    # lane adapters-thin (THE CORE FORMS): the container attribute's nested read, a keyed state attribute, the list form
    "nested_attribute", "keyed_states", "call_list",
    "read_param_times",
    # lane A3-CPP (ABI 10): the runtime's new members, and each class's python_class
    "save_bytes", "set_params", "get_param", "shaped_attribute", "estimators_attribute", "call_result", "call_pair",
    "adopt", "python_class",
    # lane W2-GEN T-CR (ABI 11): the runtime's new members and each class's model-file words
    "call_names", "stored_attribute", "has_model_file", "file_format", "fit_output",
    # lane adapt2: the held arrays, the named-array delivery, the attribute answers
    "held", "held_", "held_block", "param_attribute", "dict_attribute", "optional_attribute",
    "call_admit", "call_sparse",
    # adapters4: another model's held arrays (G4-2), a rows output in the core's dtype (G4-4)
    "held_of", "call_rows_any"}
# Names every generated scope keeps free: a member or field of one of these names would hide the type or namespace the
# generated declarations after it name (std::optional<Value> ...)
SCOPE_RESERVED = RUNTIME_NAMES | {"std", "mojolearn"}


def scope_names(owner):
    """A fresh names table of a class or struct scope, holding the names the generated code needs free."""
    names = {n: "the name %s, which the generated code uses" % n for n in SCOPE_RESERVED}
    names.update({"pack": "the struct's pack()", "pack_values": "pack()'s local variable"})
    return names


#: the kind (names.KINDS) of each word `cpp_name` is called with: the first word of `what` found here decides
_WHAT_KINDS = (("module", "module"), ("params struct", "type"), ("result object class", "type"),
               ("composed object class", "type"), ("result class", "type"), ("estimator", "estimator"),
               ("constructor", "method"), ("accessor", "method"), ("method", "method"), ("function", "function"),
               ("constant", "constant"), ("attribute", "attribute"), ("field", "field"), ("argument", "param"),
               ("parameter", "param"), ("array", "param"))


def cpp_kind(what):
    """The names.py kind of a `cpp_name` call's `what` words ("field" when none matches)."""
    for word, kind in _WHAT_KINDS:
        if word in what:
            return kind
    return "field"


def cpp_name(name, what):
    """THE C++ NAME of manifest name `name` (lane adapter-names, 2026-12-09: names.ident("cpp", ...), the one name rule
    of every adapter): a dotted name's parts joined by "_" (Class.method -> Class_method), any other non-identifier
    character "_", a digit first led by "n", every run of underscores one (C++ reserves "__"), "_X" led by "n", and a
    keyword, alternative token or standard macro with a trailing underscore (class -> class_, NULL -> NULL_). A name
    that is already a legal C++ identifier and no reserved word is kept as it is. Refused in words: no name, or a
    MOJOLEARN_* name (the C API's macros). A definition the rule renames carries names.renamed_doc in its docs."""
    if not isinstance(name, str) or not name:
        raise Refused("cpp_template: %s %r is not a C++ identifier" % (what, name))
    if name.startswith("MOJOLEARN_"):
        raise Refused("cpp_template: %s %r is a macro name of the C API" % (what, name))
    return name_rule.ident("cpp", name, cpp_kind(what))


def renamed_note(core, emitted):
    """The docs sentence of a definition whose C++ name is not its core name (names.renamed_doc), or ""."""
    return " " + name_rule.renamed_doc(core, emitted) if emitted != core else ""


def free_argument(arg, taken):
    """`arg` with "_" appended (then "_2", "_3", ...: never a double underscore, so an `arg` that already ends in "_"
    takes "2", "3", ...) until no name of `taken` is it (the argument rule, function_lines)."""
    base, k = arg, 1
    while arg in taken:
        if base.endswith("_"):
            arg = base + "%d" % (k + 1)
        else:
            arg = base + ("_" if k == 1 else "_%d" % k)
        k += 1
    return arg


def claim(scope, names, name, what):
    """Records `name` in a scope's names; two things of one name in one scope are refused."""
    if name in names:
        raise Refused("cpp_template: %s %r meets %s of the same C++ name in %s" % (what, name, names[name], scope))
    names[name] = what


# ---- literals -------------------------------------------------------------------------------------------------------

def cstr(text):
    """A C++ string literal of `text`: its UTF-8 bytes, every non-printable or non-ASCII byte as a three-digit octal
    escape (never a hex escape, which would swallow a following digit), and '?' escaped (no trigraph)."""
    out = ['"']
    for byte in text.encode("utf-8"):
        ch = chr(byte)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "?":
            out.append("\\?")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif 32 <= byte < 127:
            out.append(ch)
        else:
            out.append("\\%03o" % byte)
    out.append('"')
    return "".join(out)


def cdouble(value, what):
    v = float(value)
    if math.isinf(v) or math.isnan(v):
        raise Refused("cpp_template: %s is %r: no JSON number holds it" % (what, value))
    return repr(v)


def cint(value):
    """An int64 literal."""
    v = int(value)
    if v < -(2 ** 63) or v >= 2 ** 63:
        raise Refused("cpp_template: the integer %d does not fit an int64" % v)
    if v == -(2 ** 63):
        return "(-9223372036854775807LL - 1)"
    return "%dLL" % v


def comment(text):
    """One line of a // comment: newlines folded; a trailing backslash (a line splice) closed with a period."""
    line = " ".join(str(text).split())
    return line + "." if line.endswith("\\") else line


def py_literal(value):
    """A default as Python writes it (documentation only)."""
    if value is None:
        return "None"
    if value is True:
        return "True"
    if value is False:
        return "False"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, list):
        return "(%s)" % ", ".join(py_literal(v) for v in value) if len(value) != 1 else "(%s,)" % py_literal(value[0])
    if isinstance(value, dict):
        return "{%s}" % ", ".join("%s: %s" % (py_literal(k), py_literal(v)) for k, v in value.items())
    return repr(value)


# ---- value types (documentation) and readings -------------------------------------------------------------------

VALUE_WORDS = {"int": "int", "float": "float", "bool": "bool", "str": "str", "None": "None",
               "tuple": "tuple of numbers", "list": "list of numbers", "array": "array", "dict": "dict",
               "estimator": "estimator", "estimator_list": "list of estimators"}
# Each reading's C++ field type: a param_grid is a Grid (applied by mojolearn_estimator_grid after construction); every
# other value, a nested estimator included, is a Value (the core reads the reading)
READINGS = {"estimator", "estimator_list", "param_grid", "scorer", "cv", "program",
            # lane adapt2: C52's session tensor id (an int, or Value::tensors for a list), a hook's handle, nn3's named
            # arrays (the construction's named-array overload) and nn2b2's held arrays (a std::vector<Input> field)
            "tensor", "hook", "named_arrays", "held_arrays"}


def value_doc(p):
    parts = str(p["value"]).split("|")
    unknown = [x for x in parts if x not in VALUE_WORDS]
    if unknown:
        raise Refused("cpp_template: parameter %s has value type %s: no C++ form for %s"
                      % (p["name"], p["value"], ", ".join(unknown)))
    return " or ".join(VALUE_WORDS[x] for x in parts)


def reading(p):
    r = p.get("reading")
    if r is not None and r not in READINGS:
        raise Refused("cpp_template: parameter %s has reading %r, which the C++ template does not know"
                      % (p["name"], r))
    return r


def default_doc(p):
    if p.get("required"):
        return "required"
    if p["has_default_number"]:
        return "default %s" % {"inf": "inf", "-inf": "-inf", "nan": "nan"}.get(str(p["default_number"]),
                                                                          str(p["default_number"]))
    return "default %s" % py_literal(p.get("default"))


def column_doc(owner, p):
    """The manifest's devices / modes (ABI 7) said beside the `device` and `numeric_mode` parameters."""
    if p["name"] == "device" and owner.get("devices"):
        return (" Kernels exist for: %s; this program runs on the column of the core library it links "
                "(mojolearn::column())." % ", ".join(owner["devices"]))
    if p["name"] == "numeric_mode" and owner.get("modes"):
        return " Kernels exist for: %s; the linked core library runs one of them (mojolearn::column())." % (
            ", ".join(owner["modes"]))
    return ""


def field_name(name, kwargs=False):
    """A params struct's field of parameter `name` (lane adapter-fix): never the struct's own member pack(), pack()'s
    local pack_values or the `kwargs` field; such a parameter's field takes a trailing "_" (free_argument), as a C++
    keyword's does."""
    return free_argument(cpp_name(name, "parameter"), {"pack", "pack_values"} | ({"kwargs"} if kwargs else set()))


def params_struct(owner, params, struct, indent, scope, lend=False, kwargs=False):
    """The lines of a params struct: one std::optional field per parameter (Python's order; unset: not sent), and
    pack() (the set fields as the core's named values; a param_grid is not one: the constructor applies it). `lend`
    (an estimator's constructor parameters, ABI 11 decision (q)): pack() makes a LENDING pack (its ARRAY / INTEGERS
    values passed with MOJOLEARN_VALUE_LENT, their buffers held by the model). `kwargs` (the manifest's "kwargs": true,
    GradientBoosting's alias names): a Keywords field `kwargs` whose names pass through to the core as given."""
    names = scope_names(struct)
    out = ["%sstruct %s {" % (indent, struct)]
    packs = []
    for p in params:
        field = field_name(p["name"], kwargs)
        claim("%s::%s" % (scope, struct), names, field, "parameter %s" % p["name"])
        if reading(p) in ("held_arrays", "named_arrays"):
            # lane adapt2 (offer.held_arrays: an optimizer's params): the caller's arrays, kept by the model and handed
            # to the delivering method after NEW (never a named value); nn3's named arrays take the constructor's
            # named-array overload instead (class_lines), so no field
            if reading(p) == "held_arrays":
                out.append("%s    /// %s: the arrays the model keeps and updates in place (the caller's buffers, viewed; they "
                           "outlive the model). %s" % (indent, p["name"], comment(p.get("doc", ""))))
                out.append("%s    std::vector<Input> %s;" % (indent, field))
            continue
        doc = "%s, %s: %s%s" % (value_doc(p), default_doc(p), comment(p.get("doc", "")), column_doc(owner, p))
        if p.get("datetime_word") is not None:
            # ABI 11 (audit-p3-n-prophet X3): its times may be datetimes, passed as MOJOLEARN_VALUE_DATETIMES
            doc += " Datetimes: Value::datetimes(time points)."
        if reading(p) == "tensor":
            doc += " A session tensor id (an int), or Value::tensors(ids) for a list."
        if p.get("bytes"):
            doc += " Byte strings: Value::bytes(items)."
        if p["tuple_texts"]:
            doc += " A list of tuples: Value::tuple_texts(tuples)."
        if p.get("lent_text"):
            doc += " An integer beyond int64: Value::decimal(digits)."
        if p.get("named_value"):
            # lane forms-a (plan "named_value": MultiLabelBinarizer's classes): the core keeps it as given
            doc += " Kept as given: Value::integers (exact ints), Value::texts or Value::array (numbers)."
        if p.get("lent"):
            # lane forms-a (ABI 15): a float32 state piece lent in place (the model holds a share of the buffer)
            doc += " Value::float32(buffer) lends a float32 buffer the model holds for its state's life."
        if reading(p) == "param_grid":
            # ABI 14 (lane adapters2; core-params row 18): the grid is ONE nested value of the construction
            # (grid_value(Grid), or Value::map / Value::list), which the core checks; no grid call after it
            doc += " A grid: grid_value(Grid), or Value::map / Value::list."
        out.append("%s    /// %s" % (indent, comment(doc)))
        out.append("%s    std::optional<Value> %s;" % (indent, field))
        # (lane adapters-thin, row 9: a lending pack lends EVERY ARRAY; the "lent" key is the core's, no flag here)
        packs.append("%s        if (%s) pack_values.add(%s, *%s);" % (indent, field, cstr(p["name"]), field))
    if kwargs:
        claim("%s::%s" % (scope, struct), names, "kwargs", "the pass-through keywords (\"kwargs\": true)")
        out.append("%s    /// Any other keyword by its name (Python's **kwargs: alias names pass through to the core, which "
                   "refuses an unknown one in its words)." % indent)
        out.append("%s    Keywords kwargs;" % indent)
        packs.append("%s        pack_values.add_all(kwargs);" % indent)
    out.append("")
    out.append("%s    /// The set fields as the core's named values (borrowed from this struct: keep it alive for the "
               "call)%s." % (indent, "; every ARRAY value is LENT (the core decides view or copy): the model holds its "
                             "buffer, shared" if lend else ""))
    out.append("%s    detail::Pack pack() const {" % indent)
    out.append("%s        detail::Pack pack_values%s;" % (indent, "(true)" if lend else ""))
    if packs:
        out.append("%s        pack_values.reserve(%d);" % (indent, len(packs)))
    out += packs
    out.append("%s        return pack_values;" % indent)
    out.append("%s    }" % indent)
    out.append("%s};" % indent)
    return out


# ---- estimators: methods ------------------------------------------------------------------------------------------

ELEMENT = {"F32": "float", "F64": "double", "I32": "std::int32_t", "I64": "std::int64_t", "labels": "double"}
# A bool attribute (dtype U8, or "as": "BOOL" over float words) is stored by the core as one byte 0 / 1 per value, which
# the core converts to no other dtype (core/member_convert.mojo `member_convert` takes F32 / F64 / I32 / I64 words): it
# is read as stored, a bool (rank 0) or a Matrix<std::uint8_t> (rank 1 or 2)
BYTES = ("U8", "BOOL")
OPS = {"FIT", "PARTIAL_FIT", "PREDICT", "PREDICT_PROBA", "DECISION", "SCORE", "TRANSFORM", "INVERSE_TRANSFORM",
       "PREDICT_STD", "SCORE_SAMPLES"}
FORMS = {"self": "MOJOLEARN_OUTPUT_SELF", "rows": "MOJOLEARN_OUTPUT_ROWS", "scalar": "MOJOLEARN_OUTPUT_SCALAR",
         "result": "MOJOLEARN_OUTPUT_RESULT"}
ROLES = {"values": "MOJOLEARN_ROLE_VALUES", "class_codes": "MOJOLEARN_ROLE_CLASS_CODES",
         "cluster_labels": "MOJOLEARN_ROLE_CLUSTER_LABELS"}
INPUT_ORDER = ("X", "y", "sample_weight")
# the inputs the C++ runtime passes (lane A3-CPP: a partial fit's `classes` too, as its keyword, ABI 10; W2-GEN T-CR,
# ABI 11: every array-valued keyword input of offer.KEYWORD_INPUTS, exog and lengths, as a `const Value &` argument)
CPP_INPUTS = {"X", "y", "sample_weight"} | set(plan.KEYWORD_INPUTS)
# the MOJOLEARN_INPUT_* bit of a keyword input (capi/mojolearn_core.h; gen_member_schema.py INPUT_BITS)
KEYWORD_INPUT_BITS = {"classes": "MOJOLEARN_INPUT_CLASSES", "exog": "MOJOLEARN_INPUT_EXOG",
                      "lengths": "MOJOLEARN_INPUT_LENGTHS"}
# an output dtype as the core's MOJOLEARN_DTYPE_* word (a two-output method's arrays)
DTYPE_WORDS = {"F32": "MOJOLEARN_DTYPE_F32", "F64": "MOJOLEARN_DTYPE_F64", "I32": "MOJOLEARN_DTYPE_I32",
               "I64": "MOJOLEARN_DTYPE_I64"}
# the C++ protocol of a Python dunder method (the manifest's "protocol", lane N-SPLIT R2-4; W1C-GEN RESULT 3 (5))
PROTOCOL_NAMES = {"len": "size", "iter": "items", "getitem": "at", "call": "operator()",
                  # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit): a named method, its two
                  # keywords by name (C++ has no assignment through operator[] without a proxy object)
                  "setitem": "set_item"}


def cpp_method_reason(m):
    """Why C++ does not offer method `m` at all (offer.py's rule, less what the C++ runtime now passes: lane A3-CPP),
    or None. The C++ runtime takes several and data-sized outputs (a RESULT read by name: Outputs), methods without X
    (mojolearn_member_call_named with x NULL), an X of rank 3 (MOJOLEARN_X_STEPS) and a partial fit's `classes`;
    `method_form` then picks the form or leaves the method out with its reason."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    if m["call_form"] == "admit":
        return plan.method_left_reason(m)  # lane wire-gen (C59): Model::call_admit
    if any(i.get("scalar") for i in m["inputs"]):
        return "takes a scalar argument (%s): its C encoding is open (spec C23, Q4)" % ", ".join(
            i["name"] for i in m["inputs"] if i.get("scalar"))
    other = [i["name"] for i in m["inputs"] if i["name"] not in CPP_INPUTS]
    if other:
        return "takes %s: the C++ runtime has no form for it in this pass" % ", ".join(other)
    x = input_of(m, "X")
    if x is not None and len(shape_dims(x.get("shape"))) not in (2, 3):
        return "takes X of shape %s: the C++ runtime passes a matrix or an n x t x f array" % x.get("shape")
    return None


def cpp_estimator_reason(e):
    """offer.py's estimator rule, except that an estimator left out only for its FIT (no X, several outputs, a rank-3 X)
    is offered when C++ has a form for that fit (lane A3-CPP)."""
    base = e["reason"]
    if base is None or e["c_pending"] or (e["alias_of"] and not e["public_alias"]) or not e[
            "routed"]:  # (lane parity29: a PUBLIC alias is judged as its target is)
        return base
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    if fit is None or cpp_method_reason(fit) is not None:
        return base
    form, why = method_form(e, fit)
    return None if form is not None else "fit: %s" % why


def shape_dims(shape):
    return [] if not shape else shape.strip("[]").split(",")


def fit_takes_labels(e):
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    return bool(fit) and any(i["name"] == "y" and i.get("labels") for i in fit["inputs"])


def input_of(m, name):
    return next((i for i in m["inputs"] if i["name"] == name), None)


def pair_shape(m):
    """For a method of exactly two array outputs whose first is the call's rows output: True when the second has the
    first's shape, False when it is a vector of the first's rows; None when the second's size is not one the C++
    runtime can know (mojolearn_member_outputs answers the FIRST output only)."""
    outputs = m.get("outputs") or []
    if len(outputs) != 2 or any(o["kind_word"] != "array" for o in outputs):
        return None
    if any(o.get("dtype") not in DTYPE_WORDS for o in outputs):
        return None
    first, second = shape_dims(outputs[0].get("shape")), shape_dims(outputs[1].get("shape"))
    if not first:
        return None
    if second == first:
        return True
    if len(second) == 1 and second[0] == first[0]:
        return False
    return None


def method_form(e, m):
    """(form, None) with form fit | fit_output | partial_fit | rows | scalar | result | pair, or (None, the reason C++
    leaves it out). Lane A3-CPP (ABI 10): result (a RESULT read by name: data-sized, several or text outputs, a FIT
    whose width is known after it), pair (two array outputs of known size), methods without X (call_named with x
    NULL), a transform's y (a label transformer's labels), a partial fit on labels with its `classes`."""
    m = _method_of(m)
    if m["call_form"] == "admit":
        return "admit", None  # lane wire-gen (C59): Model::call_admit (admit_lines)
    op, form = m["op"], m["output"]["form"]
    call = m["call_form"]
    if call == "names":
        # ABI 11: call_named op MOJOLEARN_OP_NAMES, keyword input_features, the RESULT's TEXT field "names"
        return "names", None
    if op not in OPS:
        return None, "C++ runtime: operation %s has no C++ form in this pass" % op
    if form not in FORMS:
        return None, "C++ runtime: output form %s has no C++ form in this pass" % form
    y = input_of(m, "y")
    x = input_of(m, "X")
    y_sized = x is None and y is not None and not y.get("optional")
    # offer.call_form "result" (ABI 11: mojolearn_member_call_named with n_dst 0 and a RESULT keeps EVERY output of a
    # several-output, keyword-sized or X-less method). Kept on their sized-dst paths, where the core writes straight
    # into the arrays returned (no copy out of a RESULT: the Care rule): a fit output or a rows method WITHOUT X but with
    # a required y (a label transformer's, sized by y's rows: audit-a3-cpp), and a rows method of two array outputs whose
    # second size the first's answer gives (call_pair).
    keep_sized = form == "rows" and y_sized and len(m.get("outputs") or []) <= 1 \
        and not any(o.get("kind") == "data" for o in (m.get("outputs") or []))
    if call == "result" and not keep_sized:
        if form == "rows" and op != "FIT" and x is not None and len(m.get("outputs") or []) == 2 \
                and pair_shape(m) is not None and input_of(m, "sample_weight") is None:
            return "pair", None
        # mojolearn_member_call_named keeps the outputs in a RESULT (read by name): X, y and sample_weight as given
        # (absent: NULL; lane AUDIT-W2-GEN: the weights are passed, as mojolearn_member_call passes them)
        if op == "FIT" and y is not None and y.get("class_codes"):
            return None, ("C++ runtime: a RESULT fit on labels (mojolearn_member_call_named takes no `classes` word "
                          "for a fit)")
        if op == "PARTIAL_FIT":
            return None, "C++ runtime: a partial fit answering a RESULT has no C entry (call_named refuses PARTIAL_FIT)"
        return "result", None
    if op == "FIT":
        if m.get("fit_output"):
            # its size is asked of the state before the fit (mojolearn_member_outputs with op = the fit output and
            # MOJOLEARN_SIZE_FIT_OUTPUT): the core answers it or refuses in the member's words; no width rule here
            if form != "rows":
                return None, "C++ runtime: a fit output answering %s has no C++ form in this pass" % form
            # (a fit output without X or a required y is offer.call_form "result", served above: W2-GEN T-CR)
            # audit-a3-cpp: without X (a label transformer's fit_transform(y)) the runtime asks with y's rows, which the
            # core sizes it by (core/member_host_door.mojo member_host_outputs_sized `label_sized`) or refuses in words
            return "fit_output", None
        if form != "self":
            return None, "C++ runtime: a fit answering %s without a fit output has no C++ form" % form
        return "fit", None
    if op == "PARTIAL_FIT":
        # ABI 10 (lanes M-NB / M-MLPSEQ): a partial fit takes labels; its `classes` travels as its keyword
        return "partial_fit", None
    if form == "rows":
        # (W2-GEN T-CR, ABI 11: a rows method without X or a required y, and one of several outputs, is offer.call_form
        # "result", served above; the old SHARED NEED refusals of audit-a3-cpp 5 and 6 are gone with it)
        # audit-a3-cpp: without X but with a required y (a label transformer's transform(y)) the runtime asks with y's
        # rows, which the core sizes it by (core/member_host_door.mojo member_host_outputs_sized `label_sized`) or
        # refuses in words (the round-two LEFT "sizing by y's rows" is served by the core already)
        if input_of(m, "sample_weight") is not None:
            return None, ("C++ runtime: takes sample_weight for a rows output (mojolearn_member_call reads weights for "
                          "SCORE only)")
        # rows and columns (a query method's too: the query flags go with the ask) are the core's answer for each call
        # (mojolearn_member_outputs); a size the inputs do not give is refused there in words. A required y (a
        # transform's: RegressOut's covariates, a label transformer's labels) travels with the call (ABI 10)
        return "rows", None
    if form == "scalar":
        return "scalar", None
    return None, "C++ runtime: a call returning the model (other than fit / partial_fit) has no C++ form in this pass"


def inputs_mask(m):
    """The method's MOJOLEARN_INPUT_* mask as the core answers it (tools/ops/gen_member_schema.py `method_words`, the
    one rule: an optional y is MOJOLEARN_INPUT_Y_OPTIONAL, a raw y MOJOLEARN_INPUT_Y_RAW, an X of rank 3
    MOJOLEARN_INPUT_X3, and a method without a required X MOJOLEARN_INPUT_NO_X beside X when X is optional). Lane
    A3-CPP: the optional-y bit was missing here, so the conformance runner saw UMAP.fit / SelectKBest.fit / PLSRegression.fit
    / HighlyVariableGenes.fit words differ from the core's by 2048 (round-two log, cpp-ctest.log)."""
    bits, has_x = [], False
    for i in m["inputs"]:
        if i["name"] == "X":
            bits.append("MOJOLEARN_INPUT_X")
            has_x = not i.get("optional")
            if len(shape_dims(i.get("shape"))) == 3:
                bits.append("MOJOLEARN_INPUT_X3")
        elif i["name"] == "y":
            bits.append("MOJOLEARN_INPUT_Y")
            if i.get("class_codes"):
                bits.append("MOJOLEARN_INPUT_Y_CODES")
            if i.get("labels"):
                bits.append("MOJOLEARN_INPUT_Y_LABELS")
            if i.get("optional"):
                bits.append("MOJOLEARN_INPUT_Y_OPTIONAL")
            if i.get("raw"):
                bits.append("MOJOLEARN_INPUT_Y_RAW")
        elif i["name"] == "sample_weight":
            bits.append("MOJOLEARN_INPUT_WEIGHTS")
        elif i["name"] in KEYWORD_INPUT_BITS:
            # a partial fit's classes (ABI 10), exog and lengths (ABI 11): passed as the method's keywords
            bits.append(KEYWORD_INPUT_BITS[i["name"]])
        else:
            raise Refused("cpp_template: input %s has no C++ form (the C++ runtime passes X, y, sample_weight and a "
                          "partial fit's classes)" % i["name"])
    if not has_x:
        bits.append("MOJOLEARN_INPUT_NO_X")
    return " | ".join(bits)


def output_rank(m):
    """The rank of the method's first output AS THE CORE ANSWERS IT (capi/mojolearn_core_capi.mojo
    mojolearn_estimator_method_output): a method with named `outputs` gives its first output's rank
    (tools/ops/gen_member_schema.py output_words: 0 scalar, else its shape's extents, 1 without a shape); a method of
    one output gives -1 for self, 0 for a scalar and 2 for rows (a rows x width matrix, a vector being width 1), never
    the Python shape's rank. cpp/tests/conformance.cpp compares the two."""
    outputs = m.get("outputs") or []
    if outputs:
        first = outputs[0]
        if first["kind_word"] == "scalar":
            return 0
        if first.get("rank") == "call":
            return -2  # ABI 11 (W2-GEN B): the rank is known after the call (the member's export decides it)
        return len(shape_dims(first.get("shape"))) or 1
    form = m["output"]["form"]
    if form == "self":
        return -1
    if form == "scalar":
        return 0
    return 2


def method_literal(m, form):
    """The method's words as a detail::Method (the core answers the same: cpp/tests/conformance.cpp checks it)."""
    if m["output"].get("role", "values") not in ROLES:
        raise Refused("cpp_template: method %s has output role %s, which the C++ template does not know"
                      % (m["name"], m["output"].get("role")))
    fit_output = ("MOJOLEARN_OP_%s" % m["fit_output"]) if m.get("fit_output") else "0"
    query = m.get("query")
    return "detail::Method{MOJOLEARN_OP_%s, %s, %s, %s, %s, %s, %d}" % (
        m["op"], fit_output, inputs_mask(m), FORMS[m["output"]["form"]], "-1" if query is None else str(int(query)),
        ROLES[m["output"].get("role", "values")], output_rank(m))


def element_of(e, m):
    """The element type a rows output is returned as by default: a classifier's labels as double (the core decodes
    the class codes into the labels' values); else the member's own dtype (no conversion)."""
    out = m["output"]
    if out.get("role") == "class_codes" and fit_takes_labels(e):
        return "double"
    if out.get("dtype") not in ELEMENT:
        raise Refused("cpp_template: %s.%s answers dtype %s, which has no C++ element type"
                      % (e["name"], m["name"], out.get("dtype")))
    return ELEMENT[out["dtype"]]


def keyword_doc(m):
    """The method's keyword parameters (passed by name in `keywords`), one doc line."""
    if not m.get("params"):
        return []
    return ["    /// Keywords (by name): %s." % comment("; ".join(
        "%s (%s, %s): %s" % (q["name"], value_doc(q), default_doc(q), q.get("doc", "")) for q in m["params"]))]


def positional(m):
    """The method's positional argument names in Python's order: the manifest's "positional" (tools/ops/
    gen_member_schema.py `positional_order`, lane P3-W1B), which holds every input of the method; a manifest without
    it (written before that lane) is refused in words, never guessed."""
    order = m["stated_positional"]
    if not isinstance(order, list):
        raise Refused("cpp_template: method %s has no \"positional\" order in capi/mojolearn_api.json: regenerate it "
                      "(python3 tools/ops/gen_member_schema.py)" % m["name"])
    # a keyword input (exog, lengths, classes: offer.KEYWORD_INPUTS) the order does not hold goes after it (W2-GEN T-CR)
    order = list(order) + [i["name"] for i in m["inputs"]
                           if i["name"] in plan.KEYWORD_INPUTS and i["name"] not in order]
    missing = [i["name"] for i in m["inputs"] if i["name"] not in order]
    if missing:
        raise Refused("cpp_template: method %s's positional order %s leaves out its input(s) %s"
                      % (m["name"], order, ", ".join(missing)))
    return order


def signature(m):
    """(C++ parameters, call arguments X, y, w, the detail::Named list of its keyword arguments or "") of a method in
    Python's positional order (`positional`; then offer.positional_keywords as `const Value &`): a required
    input after an optional one is given a default too (absent: the core refuses its absence in its words, as a
    missing y: MOJOLEARN_INPUT_Y_OPTIONAL). A name of the order the method does not take (Python's ignored y=None of a
    fit without y) is an unnamed parameter with a default, never passed. A classifier's y is its labels: numbers, or
    text (std::vector<std::string> / TextLabels, packed once by the runtime), encoded by the core
    (MOJOLEARN_CLASSES_LABELS)."""
    inputs = {i["name"]: i for i in m["inputs"]}
    params, given, optional_seen, extra = [], {}, False, []
    taken = {"keywords"}
    for name in positional(m):
        if name in plan.KEYWORD_INPUTS and name in inputs:
            # lane A3-CPP (ABI 10): a partial fit's `classes` (Python's classes=, labels: numbers, INTEGERS or TEXTS)
            # travels as its keyword; W2-GEN T-CR (ABI 11): exog and lengths too (Value::array / Value::integers /
            # Value::texts), borrowed for the call (detail::Named); None (unset) is not sent
            arg = cpp_name(name, "argument")
            params.append("const Value &%s = Value()" % arg)
            optional_seen = True
            extra.append((name, arg))
            taken.add(arg)
            continue
        if name not in INPUT_ORDER and name not in inputs and (
                name in {a["name"] for a in m.get("arrays") or []} or
                name in {q["name"] for q in m.get("params") or []}):
            # adapters5 (genfix4 G4-4: Sequential.predict / predict_proba, X then lengths, dtype, graph): a declared
            # array or keyword of the positional order travels by name in `keywords` (as Rust's Options and Go's
            # CallOption carry it); before, the whole method was left out of C++
            continue
        if name not in INPUT_ORDER:
            raise Refused("cpp_template: %s's positional argument %s has no C++ form" % (m["name"], name))
        i = inputs.get(name)
        if i is None:
            params.append("const Input & /* %s: ignored, as Python ignores it */ = Input()" % name)
            optional_seen = True
            continue
        if i.get("optional") or optional_seen:
            params.append("const Input &%s = Input()" % name)
            optional_seen = True
        else:
            params.append("const Input &%s" % name)
        given[name] = name
        taken.add(name)
    # W2-GEN T-CR: the keywords Python takes BY POSITION after the inputs (offer.positional_keywords: MCMC's run), as
    # `const Value &` arguments with Python's default (None: not sent, the core's default applies)
    for kw in m["python_positional"]:
        # the argument rule (function_lines; lane adapter-fix): escaped, never refused, past the other arguments,
        # X / y / sample_weight and the names the signature and body use (SCOPE_RESERVED)
        arg = free_argument(cpp_name(kw, "argument"), taken | set(INPUT_ORDER) | SCOPE_RESERVED | {"out"})
        taken.add(arg)
        params.append("const Value &%s = Value()" % arg)
        extra.append((kw, arg))
    params.append("const Keywords &keywords = Keywords()")
    args = [given.get(n, "Input()") for n in INPUT_ORDER]
    named = "{%s}" % ", ".join("{%s, &%s}" % (cstr(k), a) for k, a in extra) if extra else ""
    return ", ".join(params), args, named


def method_name(m):
    """The C++ name of a method: its Python name, or for a Python protocol method (the manifest's "protocol":
    __len__ / __iter__ / __getitem__) C++'s own (size / items / at)."""
    protocol = m.get("protocol")
    if protocol is not None:
        if protocol not in PROTOCOL_NAMES:
            raise Refused("cpp_template: method %s has protocol %r, which the C++ template does not know"
                          % (m["name"], protocol))
        return PROTOCOL_NAMES[protocol]
    # W2-GEN T-CR: its public name (offer.public_name: MCMC's fit is Python's `run`)
    return cpp_name(m["public"], "method")


def with_extra(named):
    """The trailing `extra` argument of a runtime call (detail::Named of the keyword arguments), or ""."""
    return ", %s" % named if named else ""


def cpp_split_offered(m):
    """Lane adapters-thin (THE LIST FORM, plan `list_form`): True when a rows method's typed companion
    `<method>_outputs(X)` is written (a list-form method of X alone: no required y, no keyword argument, a fixed
    element type); the conformance's split cases call only such a method."""
    y = input_of(m, "y")
    return bool(plan.list_form(m) and input_of(m, "X") is not None
                and (y is None or y.get("optional")) and not value_args(m)[0]
                and not m.get("output_dtype_from_block"))


def value_args(m):
    """(the `const Value &` parameters, the detail::Named list) of a rows method's keyword arguments: its keyword
    inputs (offer.KEYWORD_INPUTS) in its order, then the keywords Python takes by position (offer.positional_keywords)."""
    params, extra = [], []
    for name in positional(m):
        if name in plan.KEYWORD_INPUTS and input_of(m, name) is not None:
            arg = cpp_name(name, "argument")
            params.append("const Value &%s = Value()" % arg)
            extra.append((name, arg))
    for kw in m["python_positional"]:
        # the argument rule (function_lines; lane adapter-fix): escaped, never refused
        arg = free_argument(cpp_name(kw, "argument"), {"X", "y", "sample_weight", "out", "keywords"} | SCOPE_RESERVED
                            | {a for _, a in extra})
        params.append("const Value &%s = Value()" % arg)
        extra.append((kw, arg))
    named = "{%s}" % ", ".join("{%s, &%s}" % (cstr(k), a) for k, a in extra) if extra else ""
    return params, named


def result_object_struct(cls, m, names):
    """(the struct's lines (empty when the class already defines it), its C++ name, the field reads) of a method's
    "result_object" ({"class", "attributes"}: Python's DecomposeResult): one Outputs::Entry per attribute, read AS
    STORED once after the call (stored_attribute). Refused when the manifest's object is not one C++ can name."""
    obj = m.get("result_object") or {}
    struct = cpp_name(obj.get("class"), "result object class")
    attrs = obj.get("attributes")
    if not isinstance(attrs, list) or not attrs:
        raise Refused("cpp_template: %s's result_object names no attributes" % m["name"])
    fields = [cpp_name(a, "result object field") for a in attrs]
    if len(set(fields)) != len(fields):
        raise Refused("cpp_template: %s's result_object has two fields of one C++ name" % m["name"])
    word = "the result object %s (%s)" % (obj.get("class"), ", ".join(attrs))
    lines = []
    if names.get(struct) != word:
        claim("class %s" % cls, names, struct, word)
        lines = ["    /// Python's %s: the fitted attributes %s returns, each read once after the call, as stored "
                 "(Outputs::Entry: its array, or texts)." % (obj.get("class"), m["name"]),
                 "    struct %s {" % struct]
        lines += ["        Outputs::Entry %s;" % f for f in fields]
        lines += ["    };", ""]
    reads = ", ".join("stored_attribute(%s)" % cstr(a) for a in attrs)
    return lines, struct, reads


def admit_lines(cls, m, name, shown_name):
    """An admit method (lane wire-gen, C59; runtime Model::call_admit): its declared arrays as Input arguments (an
    optional one may be an empty Input; a variadic list a std::vector<Input>; named arrays (name, Input) pairs), every
    keyword in `keywords` (the core checks them in Python's order and words; a list of tensors is Value::tensors); the
    result typed when the method has one output (a tensor id or int: std::int64_t; a new object: mojolearn::Estimator,
    of the class named; a number: double; RESULT fields: Outputs), else AdmitResult."""
    args, build, keys = [], [], "{}"
    taken = {"keywords", "arrays_", "keys_", "r_", "method_"}
    named = None
    held_by = []  # adapters4 (genfix4 G4-2): (param, argument) of the models whose held arrays the block passes
    for a in m.get("arrays") or []:
        if a["held"] and not m.get("arrays_named"):
            # lane adapt2 (nn2b2 W1): the construction's held arrays, in the declared place; no argument
            build.append(("held", None))
            continue
        if a["held_by"] and not m.get("arrays_named"):
            # adapters4 (genfix4 G4-2, plan "held_by"): the model given as that param (any model that keeps arrays):
            # its held arrays here (Model::held_of), itself sent as the param's value
            parg = free_argument(cpp_name(a["held_by"], "array"), taken)
            taken.add(parg)
            args.append("const Model &%s" % parg)
            build.append(("held_by", parg))
            held_by.append((a["held_by"], parg))
            continue
        arg = free_argument(cpp_name(a["name"], "array"), taken)
        taken.add(arg)
        if m.get("arrays_named"):
            args.append("const std::vector<std::pair<std::string, Input>> &%s" % arg)
            named = arg
        elif a.get("variadic"):
            args.append("const std::vector<Input> &%s" % arg)
            build.append(("list", arg))
        else:
            # (a SPARSE array, offer.sparse_array: an Input of a SparseMatrix, its descriptor and LAYOUT_SPARSE word)
            args.append("const Input &%s%s" % (arg, " = Input()" if a.get("optional") else ""))
            build.append(("one", arg))
    if named:
        body = ["        std::vector<Input> arrays_;", "        std::vector<std::string> keys_;",
                "        for (const auto &item : %s) {" % named, "            keys_.push_back(item.first);",
                "            arrays_.push_back(item.second);", "        }"]
        keys = "keys_"
    else:
        # the array block in the DECLARED order (several variadic lists: the held params, then the caller's grads)
        body = ["        std::vector<Input> arrays_;"]
        for form, arg in build:
            if form == "held":
                body.append("        arrays_.insert(arrays_.end(), held().begin(), held().end());")
            elif form == "held_by":
                body.append("        arrays_.insert(arrays_.end(), held_of(%s).begin(), held_of(%s).end());" % (arg, arg))
            elif form == "list":
                body.append("        arrays_.insert(arrays_.end(), %s.begin(), %s.end());" % (arg, arg))
            else:
                body.append("        arrays_.push_back(%s);" % arg)
    # (C++: an optional array keeps its default `= Input()` only when every later argument has one too)
    args = [x.replace(" = Input()", "") if any(" = Input()" not in y for y in args[i + 1:]) else x
            for i, x in enumerate(args)]
    outs = m.get("outputs") or []
    kinds = [o.get("kind") for o in outs]
    # the method's description, asked of the core once per process (a function-local static: no lookup per call)
    body = ["        static const detail::Method method_ = detail::method_of(python_class, %s);" % cstr(m["name"])] + body
    extra = ""
    if held_by:
        # (adapters4: the held_by models as their params' values, beside the caller's keywords: no copy of them)
        body += ["        const Value %s_value_(%s);" % (parg, parg) for _p, parg in held_by]
        extra = ", {%s}" % ", ".join("{%s, &%s_value_}" % (cstr(p), parg) for p, parg in held_by)
    call = "call_admit(method_, arrays_, %s, {%s}, keywords%s)" % (
        keys if keys != "{}" else "std::vector<std::string>()", ", ".join(cstr(k) for k in kinds), extra)
    sig = ", ".join(args + ["const Keywords &keywords = Keywords()"])
    doc = ["    /// %s: a typed core admission (its values checked by the core, in Python's order and words; every keyword "
           "in `keywords`, a list of tensors as Value::tensors). Outputs: %s." % (
               shown_name, ", ".join("%s (%s%s)" % (o.get("name"), o.get("kind"), (" " + o["kind_name"])
                                                   if o.get("kind_name") else "") for o in outs) or "none")]
    if not outs or set(kinds) <= {"none", "self"}:
        return doc + ["    %s &%s(%s) {" % (cls, name, sig)] + body + ["        %s;" % call, "        return *this;", "    }"]
    if len(outs) == 1 and kinds[0] in ("tensor", "int"):
        return doc + ["    std::int64_t %s(%s) {" % (name, sig)] + body + ["        return %s.words[0];" % call, "    }"]
    if len(outs) == 1 and kinds[0] == "scalar":
        return doc + ["    double %s(%s) {" % (name, sig)] + body + ["        return %s.value;" % call, "    }"]
    if len(outs) == 1 and kinds[0] == "state":
        return doc + ["    mojolearn::Estimator %s(%s) {" % (name, sig)] + body + [
            "        AdmitResult r_ = %s;" % call, "        return mojolearn::Estimator(std::move(r_.states[0]));", "    }"]
    if len(outs) == 1 and kinds[0] == "data" and output_container_cpp(outs[0]) is not None:
        # the one data output in its container (plan output "container_form": the adapter's wrap this wave,
        # Session.shape's tuple of ints)
        ctype, elem = output_container_cpp(outs[0])
        return doc + ["    %s %s(%s) {" % (ctype, name, sig)] + body + [
            "        return detail::output_items<%s>(%s.outputs, %s);" % (elem, call, cstr(outs[0].get("name"))),
            "    }"]
    if len(outs) == 1 and kinds[0] == "data" and plan.output_plan(outs[0])["nested"]:
        # lane adapters-thin (THE CORE FORMS, plan output "nested"): a list output as the core nested it
        return doc + ["    NestedValue %s(%s) {" % (name, sig)] + body + [
            "        return %s.outputs.take_nested(%s);" % (call, cstr(outs[0].get("name"))),
            "    }"]
    if kinds and set(kinds) <= {"tensors", "data"}:
        return doc + ["    Outputs %s(%s) {" % (name, sig)] + body + ["        return %s.outputs;" % call, "    }"]
    return doc + ["    AdmitResult %s(%s) {" % (name, sig)] + body + ["        return %s;" % call, "    }"]


def method_forms_doc(m):
    """lane forms-a round 2 (lane wiring-core's method keys, read from the method plan): the doc lines of what the
    caller hands over; the runtime adds nothing (an Input of shape {n, c, h, w} already is n rows of c*h*w)."""
    out = []
    if m.get("x_table"):
        # lane forms-c (plan.TABLE_FORM, method key x_table): the X of rows may be THE TABLE X (mojolearn.hpp Table:
        # Input(const Table &), MOJOLEARN_X_TABLE), its columns lent for the call
        out.append("    /// X may be a mojolearn::Table (numbers, texts and categorical columns, MOJOLEARN_X_TABLE): its "
                   "columns are lent for the call.")
    if m.get("x_rank4"):
        out.append("    /// X may be rank 4 (n x c x h x w, a CNN's images): Input(data, {n, c, h, w}) goes as n rows of "
                   "c*h*w values in C order (MOJOLEARN_INPUT_X4).")
    if m.get("fit_keywords_of"):
        out.append("    /// `keywords` may hold fit keywords of the estimator given as %s (Python's **fit_params): the "
                   "core forwards them and refuses an unknown name in that estimator's words." % m["fit_keywords_of"])
    # (lane runtime-decisions: the "exog_rows" doc line is gone with the key: the core takes exog in any rank)
    return out


def method_lines(e, cls, m, form, names):
    """The C++ member functions of one offered method (claiming their names in the class scope); a method the name
    rule renames (cpp_name: a keyword's trailing underscore, a dotted or non-identifier name) opens with its core
    name (names.renamed_doc). A protocol method's C++ name (size, items, at) is C++'s idiom, not a rename."""
    lines = _method_lines(e, cls, m, form, names)
    if m.get("protocol") is None and method_name(m) != m["public"]:
        lines = ["    /// %s" % name_rule.renamed_doc(m["public"], method_name(m))] + lines
    return lines


def _method_lines(e, cls, m, form, names):
    name = method_name(m)
    claim("class %s" % cls, names, name, "method %s" % m["name"])
    shown_name = m["public"]
    if form == "admit" and m["hidden"]:
        # lane adapt2 (nn2b2 W2, offer.hidden): the adapter's own call (bind_params runs through Model::bind_held; an
        # ImportedProgram's io): private; a Python attribute built from its JSON document ("python_attributes_from")
        # is one public accessor of the document's text, named for the method's output
        lines = ["private:"] + admit_lines(cls, m, name, shown_name) + ["public:"]
        attrs = m.get("python_attributes_from") or []
        outs = m.get("outputs") or []
        if attrs and len(outs) == 1 and outs[0].get("kind") == "data" and outs[0].get("text") == "json":
            acc = cpp_name(outs[0]["name"] + "_json", "accessor")
            claim("class %s" % cls, names, acc, "the JSON document of %s" % m["name"])
            lines += ["    /// The JSON document holding Python's attributes %s (each a key of it)." % ", ".join(attrs),
                      "    std::string %s() {" % acc,
                      "        const Outputs doc_ = %s();" % name,
                      "        const std::vector<std::string> &t_ = doc_.texts(%s);" % cstr(outs[0]["name"]),
                      "        return t_.empty() ? std::string() : t_[0];",
                      "    }"]
        return lines
    if form == "admit":
        return admit_lines(cls, m, name, shown_name)
    if form == "names":
        # ABI 11 (W2-GEN T-CR): get_feature_names_out, answered by the core (op MOJOLEARN_OP_NAMES, a RESULT's TEXT field
        # "names"); input_features: Value::texts({...}), a text, or None (not sent)
        return ["    /// %s(input_features): the output feature names (the core answers them; input_features: "
                "Value::texts, a text, or None)." % shown_name,
                "    std::vector<std::string> %s(const Value &input_features = Value(), "
                "const Keywords &keywords = Keywords()) {" % name,
                "        return call_names(input_features, keywords);",
                "    }"]
    lit = method_literal(m, form)
    y = input_of(m, "y")
    labels_y = y is not None and y.get("class_codes")
    labels_doc = ("; y is the class labels, numbers (float, double, int32 or int64) or text (std::vector<std::string>, "
                  "TextLabels), encoded by the core")
    params, (X, yy, w), named = signature(m)
    extra = with_extra(named)
    shown = ", ".join(positional(m) + m["python_positional"]) if form != "rows" else "X"
    out = []
    if m.get("result_object"):
        # W2-GEN T-CR: the method returns Python's result object (STL fit's DecomposeResult): the fit, then a struct of
        # the attribute reads
        if form not in ("fit", "partial_fit"):
            raise Refused("cpp_template: %s returns a result object from a %s call, which the C++ form gives for a fit "
                          "only" % (m["name"], form))
        lines, struct, reads = result_object_struct(cls, m, names)
        out += lines
        out.append("    /// %s(%s): fits the model in place and returns Python's %s (the attributes read after the fit)%s."
                   % (shown_name, shown, m["result_object"].get("class"), labels_doc if labels_y else ""))
        out += keyword_doc(m)
        out.append("    %s %s(%s) {" % (struct, name, params))
        out.append("        fit_with(%s, %s, %s, %s, keywords, %s%s);" % (
            lit, X, yy, w, "MOJOLEARN_OP_PARTIAL_FIT" if form == "partial_fit" else "0", extra))
        out.append("        return %s{%s};" % (struct, reads))
        out.append("    }")
        return out
    if form == "fit":
        out.append("    /// %s(%s): fits the model in place and returns it%s." % (
            shown_name, shown, labels_doc if labels_y else ""))
        out += keyword_doc(m)
        out.append("    %s &%s(%s) {" % (cls, name, params))
        out.append("        fit_with(%s, %s, %s, %s, keywords%s);" % (lit, X, yy, w, (", 0" + extra) if extra else ""))
        out.append("        return *this;")
        out.append("    }")
    elif form == "partial_fit":
        out.append("    /// %s(%s): one more batch over the fitted state; returns the model%s%s." % (
            shown_name, shown, labels_doc if labels_y else "",
            "; classes: the labels of every batch (numbers, Value::integers or Value::texts), needed at the first call"
            if input_of(m, "classes") is not None else ""))
        out += keyword_doc(m)
        out.append("    %s &%s(%s) {" % (cls, name, params))
        out.append("        fit_with(%s, %s, %s, %s, keywords, MOJOLEARN_OP_PARTIAL_FIT%s);" % (lit, X, yy, w, extra))
        out.append("        return *this;")
        out.append("    }")
    elif form == "result":
        protocol = m.get("protocol")
        # lane adapters-thin (row 10, plan "nested_answer"): the core answers the dict of dicts by dotted names, nested
        # by the one reader (no "a__b" key split here)
        nested = (" Python's result[a][b] is outputs.nested(a).at(b)." if m.get("nested_answer") else "")
        out.append("    /// %s(%s): %s, every output by name, in the outputs' order (Outputs: %s).%s" % (
            shown_name, shown, "runs the fit and answers" if m["op"] == "FIT" else "answers",
            ", ".join("%s %s" % (o["name"], o.get("dtype")) for o in (m.get("outputs") or [])) or "the RESULT's fields",
            nested))
        out += keyword_doc(m)
        if protocol == "getitem":
            # Python's obj[ind]: the method's one keyword (its index) as C++'s at(ind), borrowed for the call
            key = (m.get("params") or [{"name": "ind"}])[0]["name"]
            # (the argument rule: never the local `index` or `keywords`)
            arg = free_argument(cpp_name(key, "parameter"), {"index", "keywords"})
            out.append("    Outputs %s(std::int64_t %s, const Keywords &keywords = Keywords()) {" % (name, arg))
            out.append("        const Value index(%s);" % arg)
            out.append("        return call_result(%s, %s, %s, %s, keywords, {{%s, &index}});" % (
                lit, X, yy, w, cstr(key)))
        else:
            out.append("    Outputs %s(%s) {" % (name, params))
            out.append("        return call_result(%s, %s, %s, %s, keywords%s);" % (lit, X, yy, w, extra))
        out.append("    }")
    elif form == "pair":
        first, second = m["outputs"][0], m["outputs"][1]
        out.append("    /// %s(%s): two outputs by name (Outputs): %s (%s %s), sized by the core for the call, and %s "
                   "(%s %s), written straight into the arrays returned." % (
                       shown_name, shown, first["name"], first.get("dtype"), first.get("shape"),
                       second["name"], second.get("dtype"), second.get("shape")))
        out += keyword_doc(m)
        out.append("    Outputs %s(%s) {" % (name, params))
        out.append("        return call_pair(%s, %s, %s, keywords, %s, %s, %s, %s, %s%s);" % (
            lit, X, yy, cstr(first["name"]), DTYPE_WORDS[first["dtype"]], cstr(second["name"]),
            DTYPE_WORDS[second["dtype"]], "true" if pair_shape(m) else "false", extra))
        out.append("    }")
    elif form == "fit_output":
        out.append("    /// %s(%s): fits the model in place and returns the training rows' %s (%s %s, sized by the core "
                   "before the fit; T: the element type wanted)%s." % (
                       shown_name, shown, str(m["fit_output"]).lower(), m["output"].get("dtype"),
                       m["output"].get("shape"), labels_doc if labels_y else ""))
        out += keyword_doc(m)
        out.append("    template <class T = %s>" % element_of(e, m))
        out.append("    Matrix<T> %s(%s) {" % (name, params))
        out.append("        return fit_output<T>(%s, %s, %s, %s, keywords%s);" % (lit, X, yy, w, extra))
        out.append("    }")
    elif form == "rows":
        takes_y = y is not None and not y.get("optional")
        ignored = (" (Python's y=None of this method is ignored there and is not a C++ argument)"
                   if y is not None and not takes_y else "")
        index = (" (a model fitted on text labels answers the class index into classes_text(): %s_text gives the "
                 "texts)" % shown_name) if (m["output"].get("role") == "class_codes" and fit_takes_labels(e)
                                            and input_of(m, "X") is not None) else ""
        args_doc = ", ".join(n for n, on in (("X", input_of(m, "X") is not None), ("y", takes_y)) if on)
        out.append("    /// %s(%s): %s %s rows, role %s%s%s, sized by the core for the call; T: the element type wanted "
                   "(the core converts once), or write into your own Output view." % (
                       shown_name, args_doc, m["output"].get("dtype"), m["output"].get("shape"),
                       m["output"].get("role", "values"), index, ignored))
        out += keyword_doc(m)
        # lane A3-CPP (ABI 10): a transform that takes y (RegressOut's covariates, a label transformer's labels, numbers
        # or text) passes it with the call; audit-a3-cpp: a method WITHOUT X takes y alone (sized by y's rows); W2-GEN
        # T-CR: its keyword inputs and positional keywords as `const Value &` arguments, borrowed for the call
        has_x = input_of(m, "X") is not None
        x_param, x_arg = ("const Input &X", "X") if has_x else ("", "Input()")
        kparams, knamed = value_args(m)
        y_param = "const Input &y" if takes_y else ""
        y_arg = ", y" if takes_y else (", Input()" if knamed else "")
        kextra = with_extra(knamed)
        first = ", ".join(p for p in [x_param, y_param] + kparams if p)
        lead = first + ", " if first else ""
        # lane adapters-thin (THE LIST FORM, plan `list_form`; C++'s return type is one Matrix): a list-form method keeps
        # its one-array forms, whose dst call the CORE refuses for a fit of several outputs (in its words, naming the
        # list), and gains `<method>_outputs`, the RESULT call answering one Matrix per output (call_list). Nothing is
        # read after the call. (Deleted: split_refuse's counts read, call_split's column cut.)
        sb = plan.list_form(m)
        split = cpp_name(shown_name + "_outputs", "method") if sb else None
        if sb and not cpp_split_offered(m):
            raise Refused("cpp_template: %s.%s answers a list of outputs (list_form) but has no C++ companion form "
                          "(a keyword argument or a dtype from the block)" % (e["name"], m["name"]))
        if sb:
            out.append("    /// %s" % plan.split_doc(sb, split + "()", "whole"))
        if m["output_dtype_from_block"]:
            # adapters4 (genfix4 G4-4): the model's own dtype (the core's OUTPUTS answer), never a fixed float32
            out.append("    AnyArray %s(%sconst Keywords &keywords = Keywords()) {" % (name, lead))
            out.append("        return call_rows_any(%s, %s, keywords%s%s);" % (lit, x_arg, y_arg, kextra))
        else:
            out.append("    template <class T = %s>" % element_of(e, m))
            out.append("    Matrix<T> %s(%sconst Keywords &keywords = Keywords()) {" % (name, lead))
            out.append("        return call_rows<T>(%s, %s, keywords%s%s);" % (lit, x_arg, y_arg, kextra))
        out.append("    }")
        if not kparams:
            # (the Output overload takes the keyword arguments' place: with them, `f(X, out)` would be ambiguous)
            out.append("    void %s(%sconst Output &out, const Keywords &keywords = Keywords()) {" % (name, lead))
            out.append("        call_into(%s, %s, out, keywords%s);" % (lit, x_arg, y_arg))
            out.append("    }")
        if sb:
            claim("class %s" % cls, names, split, "the list form of method %s" % m["name"])
            out.append("    /// %s(X): %s" % (split, plan.split_doc(sb, None, "parts")))
            out.append("    template <class T = %s>" % element_of(e, m))
            out.append("    std::vector<Matrix<T>> %s(const Input &X, const Keywords &keywords = Keywords()) {" % split)
            out.append("        return call_list<T>(%s, X, keywords);" % lit)
            out.append("    }")
        if has_x and m["output"].get("role") == "class_codes" and fit_takes_labels(e):
            text = cpp_name(shown_name + "_text", "method")
            claim("class %s" % cls, names, text, "the text form of method %s" % m["name"])
            out.append("    /// %s(X): the labels of a model fitted on TEXT labels, as those texts (the class index "
                       "the core answers, mapped through classes_text()); a model fitted on numeric labels is "
                       "refused (its %s answers the labels themselves)." % (text, shown_name))
            out += keyword_doc(m)
            out.append("    std::vector<std::string> %s(const Input &X, %sconst Keywords &keywords = Keywords()) {" % (
                text, "".join(p + ", " for p in kparams)))
            out.append("        return call_labels(%s, X, keywords%s);" % (lit, kextra))
            out.append("    }")
    elif form == "scalar":
        out.append("    /// %s(%s): one number%s." % (shown_name, shown, labels_doc if labels_y else ""))
        out += keyword_doc(m)
        if m.get("protocol") == "len":
            # Python's len(obj): an int
            out.append("    std::int64_t %s(%s) {" % (name, params))
            out.append("        return static_cast<std::int64_t>(call_scalar(%s, %s, %s, %s, keywords%s));" % (
                lit, X, yy, w, extra))
        else:
            out.append("    double %s(%s) {" % (name, params))
            out.append("        return call_scalar(%s, %s, %s, %s, keywords%s);" % (lit, X, yy, w, extra))
        out.append("    }")
    return out


# ---- estimators: attributes ------------------------------------------------------------------------------------------

#: the C++ element of one container item type (plan output "container_form")
CPP_ITEM = {"int": "std::int64_t", "float": "double", "bool": "bool"}


def kept_container(o):
    """(item types, rows, width) of a FUNCTION output whose container the adapter still presents this wave (plan
    output "container_form", plan.output_container: causal's band tuple, model_selection's fold_sizes rows; open
    decision 5), or None (a split, list or per_item output is the core's: read nested). Width: the stated "width",
    else the item types when several, else 0 (the runtime's rule: the read's columns when rank 2, else pairs)."""
    cf = plan.output_container(o)
    if cf is None or cf["container"] not in ("tuple", "list"):
        return None
    items = cf["item_types"]
    width = o.get("width") if isinstance(o.get("width"), int) else (len(items) if len(items) > 1 else 0)
    return items, cf["rows"], width


def output_container_cpp(o):
    """(C++ type, element) of an admit method's one data output in its container (plan output "container_form":
    Session.shape a tuple of ints, learning_rates a list of floats; the adapter's wrap this wave), or None."""
    cf = plan.output_container(o)
    if cf is None or cf["container"] not in ("tuple", "list") or cf["rows"]:
        return None
    items = set(cf["item_types"]) or {"float"}
    if len(items) != 1 or next(iter(items)) not in ("int", "float"):
        return None
    elem = CPP_ITEM[next(iter(items))]
    return "std::vector<%s>" % elem, elem


def attribute_nested(a):
    """True when an attribute is read NESTED (lane adapters-thin, K4: plan attribute "nested", a tuple / list / csr
    container the core writes, MOJOLEARN_PRESENT_RESULT): `NestedValue name()`, the one nested reader."""
    return bool(a.get("nested")) and not a.get("state")


def keyed_state_cpp(a, attributes):
    """(C++ map type, expression) of a STATE attribute keyed by another (plan "keyed_states": SurvivalX's fitters_ by
    causes_), the one container the adapter still builds (two reads, Model::keyed_states), or None."""
    keys = a.get("keyed_states")
    if not keys:
        return None
    source = next((x for x in attributes if x.get("name") == keys), {})
    ktype = "std::string" if source.get("dtype") == "text" else "double"
    return ("std::map<%s, Estimator>" % ktype,
            "keyed_states<%s>(%s, %s)" % (ktype, cstr(keys), cstr(a["name"])))


def function_forms_cpp(f):
    """The detail::OutputForm items of a function (FunctionTable): each output the adapter still presents (a kept
    container, a flag, states with their families, one handle: contract K3 (c) and K8) and, lane adapters-thin, each
    output the core answers nested (`nested`: no dst, Outputs::nested) and each sizes output the core cuts by and
    leaves (`sizes`: no dst, not offered), or [] when none. Fields: name, items, rows, width, boolean, family, handle,
    handle_family, given, nested, sizes."""
    items = []
    bools = set(f.get("bool_outputs") or [])
    sizes = set(f.get("sizes_outputs") or [])

    def form(name, kept=("", False, 0), boolean=False, family="", handle=False, handle_family=0, given="",
             nested=False, is_sizes=False):
        return "{%s, %s, %s, %d, %s, %s, %s, %d, %s, %s, %s}" % (
            cstr(name), cstr(kept[0]), "true" if kept[1] else "false", kept[2], "true" if boolean else "false",
            cstr(family), "true" if handle else "false", handle_family, cstr(given), "true" if nested else "false",
            "true" if is_sizes else "false")

    for o in f["outputs"]:
        # lane forms-a round 2 (lane wiring-core's function output keys): a flag (bool_outputs), NEW states with their
        # families output (state_family), one handle of a known family (handle_family / given_param)
        if o["name"] in sizes:
            items.append(form(o["name"], is_sizes=True))
            continue
        if o["name"] in bools:
            items.append(form(o["name"], boolean=True))
            continue
        if o.get("state_family"):
            items.append(form(o["name"], family=o["state_family"]))
            continue
        if "handle_family" in o:
            items.append(form(o["name"], handle=True, handle_family=int(o["handle_family"]),
                              given=o.get("given_param") or ""))
            continue
        kept = kept_container(o)
        if kept is not None:
            items.append(form(o["name"], kept=(",".join(kept[0]), kept[1], kept[2])))
            continue
        if o.get("nested"):
            items.append(form(o["name"], nested=True))
    return items


def attribute_form(a):
    """(form, element) with form list | text | texts | flag | bytes | integer | number | matrix, or (None, reason)."""
    answer = a["answer"]
    if answer is not None:
        # lane adapt2: the class's constant, the construction value, a dict over the manifest's keys, an int read whose
        # sentinel is none (attribute_lines)
        return answer, None
    if a.get("c_pending"):
        return None, "C path: %s" % a["c_pending"]
    if a.get("result"):
        # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name)
        return None, "a RESULT attribute (mojolearn_estimator_result): no C++ reader of its fields here yet"
    if a.get("keyed_states"):
        # a state attribute keyed by another (plan "keyed_states"): std::map of the two reads (contract K4 "Kept")
        return "keyed_states", None
    if attribute_nested(a):
        # lane adapters-thin (K4): a container the core writes nested (MOJOLEARN_PRESENT_RESULT): NestedValue
        return "nested", None
    if a.get("none"):
        # ABI 11 (W2-GEN T-CR): always Python's None: no C read; C++'s none
        return "none", None
    if a.get("self"):
        return "self", None  # misc-b W5: the estimator itself
    if a.get("ragged_lengths"):
        # lm1 G5: split by a lengths block the manifest names no reader of
        return None, ("a list of byte strings split by a lengths block the manifest names no reader of: read its bytes "
                      "with Model::attribute")
    if a.get("text") in ("utf8", "json"):
        # lm1 G2: a U8 attribute of UTF-8 text / a JSON document (the standard library has no JSON value: its text)
        return "u8text", None
    if a["compose_given"]:
        # Python's monitor_ object: a struct of attribute reads and parameter values
        return "compose", None
    if a.get("state"):
        # lane A3-CPP (ABI 10 decision (d)): new models the caller owns (mojolearn_estimator_result); ABI 11: each of
        # ITS class (mojolearn_estimator_class), nothing named by the caller
        return "state", None
    if a.get("list"):
        return "list", None
    if a.get("dtype_from_block"):
        # ABI 11: the dtype is the read's (F64, I64 or TEXT per call): read as stored
        return "stored", None
    dtype = a.get("as") or a.get("dtype")
    rank = a.get("rank")
    if a.get("shape_by_state") or (rank == 3 and dtype in ELEMENT):
        # lane A3-CPP (ABI 10 decision (f)): read in its run-time shape (mojolearn_estimator_attribute_shape) as one
        # float64 AnyArray of rank 0 .. 3
        return "shaped", None
    if dtype == "text":
        if rank == 0:
            return "text", None
        if rank == 1:
            return "texts", None
        return None, "C++ runtime: a text attribute of rank %s has no C++ form" % rank
    if dtype in BYTES:
        if rank == 0:
            return "flag", None
        if rank in (1, 2):
            return "bytes", None
        return None, "C++ runtime: a bool attribute of rank %s has no C++ form in this pass" % rank
    if dtype not in ELEMENT:
        return None, "C++ runtime: dtype %s has no C++ element type" % dtype
    if rank == 0:
        return ("integer" if dtype in ("I32", "I64") else "number"), None
    if rank in (1, 2):
        return "matrix", ELEMENT[dtype]
    return None, "C++ runtime: an attribute of rank %s has no C++ form in this pass" % rank


def attribute_lines(cls, a, form, element, names):
    name = cpp_name(a["name"], "attribute")
    claim("class %s" % cls, names, name, "attribute %s" % a["name"])
    out = ["    /// %s: %s%s" % (a["name"], comment(a.get("doc", "")), renamed_note(a["name"], name))]
    key = cstr(a["name"])
    if form == "class_value":
        out.append("    /// The class's constant (no core read).")
        out.append("    static constexpr const char *%s() noexcept { return %s; }" % (name, cstr(str(a["class_value"]))))
    elif form == "param":
        out.append("    /// The construction value (get_params()[%s]: the record, no fitted read)." % key)
        out.append("    Value %s() { return param_attribute(%s); }" % (name, key))
    elif form == "dict_keys":
        out.append("    /// Python's dict over the keys %s of the float64 values read (none read: empty)." % ", ".join(
            a["dict_keys"]))
        out.append("    std::vector<std::pair<std::string, double>> %s() { return dict_attribute(%s, {%s}); }" % (
            name, key, ", ".join(cstr(k) for k in a["dict_keys"])))
    elif form == "none_sentinel":
        # ABI 14 (lane adapters2; core-labels-out row 9): the core's OPTIONAL items, no sentinel compared here
        out.append("    /// Each entry Python holds as None is std::nullopt; an attribute that is None is std::nullopt.")
        out.append("    std::optional<std::vector<std::optional<std::int64_t>>> %s() { return optional_attribute(%s); }"
                   % (name, key))
    elif form == "none":
        out.append("    /// Always Python's None (no core read).")
        out.append("    none_t %s() const noexcept { return none; }" % name)
    elif form == "nested":
        # lane adapters-thin (K4): ONE mojolearn_estimator_result read by the one nested reader; each item in the type
        # the core wrote, a row's width and a CSR's shape the core's (Model::nested_attribute)
        out.append("    /// Python's %s as the core nests it (NestedValue: a tuple / list of items, one per row, or a "
                   "sparse matrix: sparse())." % (a.get("container") or "container"))
        out.append("    NestedValue %s() { return nested_attribute(%s); }" % (name, key))
    elif form == "keyed_states":
        ctype, expr = a["_keyed_cpp"]
        out.append("    /// Python's dict of new models keyed by %s (two reads, in order)." % a["keyed_states"])
        out.append("    %s %s() { return %s; }" % (ctype, name, expr))
    elif form == "compose":
        comp = a["compose"]
        struct = cpp_name(comp["class"], "composed object class")
        fields = dict(comp["fields"])
        params = dict(comp["params"])
        word = "the composed object %s" % comp.get("class")
        if names.get(struct) != word:
            claim("class %s" % cls, names, struct, word)
            members = [cpp_name(f, "composed field") for f in list(fields) + list(params)]
            if len(set(members)) != len(members):
                raise Refused("cpp_template: %s's composed object has two members of one C++ name" % a["name"])
            out.append("    /// Python's %s: its fitted fields read as stored (Outputs::Entry), its settings as Values."
                       % comp.get("class"))
            out.append("    struct %s {" % struct)
            out += ["        Outputs::Entry %s;" % cpp_name(f, "composed field") for f in fields]
            out += ["        Value %s;" % cpp_name(p, "composed field") for p in params]
            out.append("    };")
        reads = ["stored_attribute(%s)" % cstr(src) for src in fields.values()]
        reads += ["get_param(%s)" % cstr(src) for src in params.values()]
        out.append("    %s %s() { return %s{%s}; }" % (struct, name, struct, ", ".join(reads)))
    elif form == "stored":
        out.append("    /// Its dtype is the read's (F64, I64 or TEXT per call): read as stored (Outputs::Entry).")
        out.append("    Outputs::Entry %s() { return stored_attribute(%s); }" % (name, key))
    elif form == "state":
        out.append("    /// New models the caller owns (one, or one per item), each of its own class as the core keeps it.")
        out.append("    std::vector<Estimator> %s() { return estimators_attribute(%s); }" % (name, key))
    elif form == "shaped":
        out.append("    /// In its run-time shape (%s by the model's settings), as float64." % " | ".join(
            a.get("shapes") or [str(a.get("shape"))]))
        out.append("    AnyArray %s() { return shaped_attribute(%s); }" % (name, key))
    elif form == "list":
        out.append("    std::vector<Matrix<double>> %s() { return list_attribute(%s); }" % (name, key))
    elif form == "text":
        out.append("    std::string %s() { return text_attribute(%s); }" % (name, key))
    elif form == "texts":
        out.append("    std::vector<std::string> %s() { return texts_attribute(%s); }" % (name, key))
    elif form == "flag":
        out.append("    bool %s() { return flag_attribute(%s); }" % (name, key))
    elif form == "bytes":
        out.append("    Matrix<std::uint8_t> %s() { return bytes_attribute(%s); }" % (name, key))
    elif form == "self":
        out.append("    /// The estimator itself (Python's attribute is the object).")
        out.append("    %s &%s() noexcept { return *this; }" % (cls, name))
    elif form == "u8text":
        out.append("    /// %s (the core's bytes)." % ("A JSON document's text" if a.get("text") == "json" else "UTF-8 text"))
        out.append("    std::string %s() {" % name)
        out.append("        const Matrix<std::uint8_t> b = bytes_attribute(%s);" % key)
        out.append("        return std::string(reinterpret_cast<const char *>(b.data()), b.size());")
        out.append("    }")
    elif form == "integer":
        out.append("    std::int64_t %s() { return integer_attribute(%s); }" % (name, key))
    elif form == "number":
        out.append("    double %s() { return scalar_attribute(%s); }" % (name, key))
    else:
        out.append("    template <class T = %s>" % element)
        out.append("    Matrix<T> %s() { return attribute<T>(%s); }" % (name, key))
    return out


# ---- estimators: classes ---------------------------------------------------------------------------------------------

def cpp_offered(plans):
    """The estimators C++ offers (the shared rule, less what the C++ runtime now passes: `cpp_estimator_reason`,
    `cpp_method_reason`; lane A3-CPP), each with its methods' C++ form (`cpp_methods`: [(method, form)]) and attributes
    (`cpp_attributes`: [(attribute, form, element)]); every item C++ leaves out joins `left` with its reason."""
    estimators, left = [], []
    for full in plans["estimators"]:
        reason = cpp_estimator_reason(full)
        if reason:
            left.append((full["name"], None, reason))
            continue
        offered_methods = []
        for m in full["methods"]:
            why = cpp_method_reason(m)
            if why:
                left.append((full["name"], m["name"], why))
            else:
                offered_methods.append(m)
        estimators.append(dict(full, offered_methods=offered_methods))
    for e in estimators:
        methods = []
        for m in e["offered_methods"]:
            form, reason = method_form(e, m)
            if form is None:
                left.append((e["name"], m["name"], reason))
            else:
                methods.append((m, form))
        e["cpp_methods"] = methods
        attrs = []
        for a in e["attributes"]:
            form, element = attribute_form(a)
            if form is None:
                left.append((e["name"], a["name"] + " (attribute)", element))
            else:
                attrs.append((a, form, element))
        e["cpp_attributes"] = attrs
    return estimators, left


def iterated_cpp(e, m):
    """(window method, total method, chunk) of a method answered lazily (manifest "iterated": {"window", "total",
    "chunk"}: LeavePOut.split over split_window, as python_template.py's generator), or None (no "iterated", or its
    window / total method not offered in C++)."""
    it = m.get("iterated")
    if not isinstance(it, dict) or not it.get("window") or not it.get("total"):
        return None
    offered = {x["name"]: x for x, _form in e.get("cpp_methods") or []}
    window, total = offered.get(it["window"]), offered.get(it["total"])
    if window is None or total is None:
        return None
    return window, total, int(it.get("chunk") or 1)


def lazy_lines(cls, m, lazy, names):
    """The public method of an iterated answer: detail::Windows over the window method's calls (start / count as its
    keywords), its total the total method's first output, read once. Nothing computed here."""
    window, total, chunk = lazy
    name = method_name(m)
    claim("class %s" % cls, names, name, "method %s (lazy)" % m["name"])
    count = ((total.get("outputs") or [{}])[0]).get("name") or total["name"]
    return ["    /// %s(X): Python's %s, lazily: one window of at most %d splits read from the core at a time (%s); "
            "walk it with next(Outputs &). It views X and this model: keep both alive while you walk it."
            % (m["public"], m["public"], chunk, window["name"]),
            "    Windows %s(const Input &X, const Keywords &keywords = Keywords()) {" % name,
            "        const std::int64_t total_ = detail::count_of(%s(X), %s);" % (method_name(total), cstr(count)),
            "        return Windows([this, X, keywords](std::int64_t start_, std::int64_t count_) {",
            "            Keywords window_ = keywords;",
            "            window_.set(\"start\", start_).set(\"count\", count_);",
            "            return %s(X, window_);" % method_name(window),
            "        }, total_, %d);" % chunk,
            "    }"]


def class_lines(e, top, left_classes=None):
    cls = cpp_name(e["name"], "estimator")
    claim("namespace mojolearn", top, cls, "estimator %s" % e["name"])
    names = {n: "the name %s, which the generated code uses" % n for n in SCOPE_RESERVED}
    names.update({n: "the runtime Model's member %s" % n for n in MODEL_MEMBERS})
    names[cls] = "the class's own name"
    required = any(p.get("required") for p in e["params"])
    grids = [p for p in e["params"] if reading(p) == "param_grid"]
    # W2-GEN T-CR: "construct_input": "data" (WaveletPacket(data, ...)): the constructor takes the data and fits it (the
    # manifest's fit, by its words); no fit is offered beside it
    # (lane wire-gen: any construct_input name; BatchFeed's batches go to a fit that declares "arrays" as its array block)
    by_data = bool(e.get("construct_input"))
    data_fit = None
    if by_data:
        data_fit = next((m for m, form in e["cpp_methods"] if m["name"] == "fit" and form == "fit"), None)
        if data_fit is None:
            raise Refused("cpp_template: %s takes its data at construction (construct_input data), and C++ offers no fit "
                          "form to run it" % e["name"])
    made_by = (" Python makes it with %s(...); here its constructor." % e["python_def"]) if e.get("python_def") else ""
    out = ["/// %s" % comment(e["doc"]),
           "///",
           "/// Role: %s. Kernels exist for: %s (modes: %s); every model runs on the column of the linked core library "
           "(mojolearn::column()).%s%s" % (e["role"], ", ".join(e.get("devices", [])), ", ".join(e.get("modes", [])),
                                           made_by, renamed_note(e["name"], cls)),
           "class %s : public Model {" % cls,
           "public:",
           "    /// The constructor's parameters (Python's names and order). A field left unset is not sent: the core's "
           "default applies."]
    out += params_struct(e, e["params"], "Params", "    ", cls, lend=True, kwargs=bool(e.get("kwargs")))
    out.append("")
    # lane adapt2: a construction whose required named arrays travel only through the construct_with overload (nn3) has
    # no plain constructor (Python's requires them); held arrays (offer.held_arrays) are a Params field bound after NEW
    named_only = any(p.get("required") and reading(p) == "named_arrays" for p in e["params"]) and e.get("construct_with")
    held = [(e["params"][h["param_index"]], h["method"]) for h in e["held"]]
    # ABI 14 (lane adapters2; core-state row 28): ONE C call makes the state, hands its array block to the methods the
    # schema delivers it to and runs the constructing fit (the Model constructor of the block: new_with_block); a grid
    # is a nested value of the construction (core-params row 18). (Deleted: apply_grid, bind_held, the constructing
    # fit's second call.)
    base = "Model(%s, params.pack())" % cstr(e["name"])
    if by_data and data_fit.get("arrays"):
        base = "Model(%s, params.pack(), {{%s, data}}, Input())" % (cstr(e["name"]), cstr(data_fit["arrays"][0]["name"]))
    elif by_data:
        base = "Model(%s, params.pack(), {}, data)" % cstr(e["name"])
    elif held:
        hp = held[0][0]
        base = "Model(%s, params.pack(), held_block(params.%s), Input())" % (
            cstr(e["name"]), field_name(hp["name"], bool(e.get("kwargs"))))
    if named_only:
        pass
    elif by_data:
        out.append("    /// A new model fitted on `data` (Python's %s(data, ...): the constructor takes the data and "
                   "fits); the constructor-stage checks run first, as in Python." % e["name"])
        out.append("    explicit %s(const Input &data, const Params &params%s) : %s {" % (
            cls, "" if required else " = Params()", base))
    elif required:
        out.append("    /// A new unfitted model (its required parameters must be set); the constructor-stage checks "
                   "run now, the others at fit, as in Python.")
        out.append("    explicit %s(const Params &params) : %s {" % (cls, base))
    else:
        out.append("    /// A new unfitted model; the constructor-stage checks run now, the others at fit, as in "
                   "Python.")
        out.append("    explicit %s(const Params &params = Params()) : %s {" % (cls, base))
    if not named_only:
        for p, _m in held:
            # lane adapt2 (nn2b2 W1): the arrays kept (the core wrote them into its block in the construction's call)
            out.append("        held_ = params.%s;" % field_name(p["name"], bool(e.get("kwargs"))))
        out.append("    }")
    for p, m in [(e["params"][d["param_index"]], {"name": d["method"]}) for d in e["dict_delivered"]]:
        # lane adapt2 (lm2b GEN 3): the value's dict form, named arrays, as the construction's block, which
        # mojolearn_estimator_new_with_block delivers to the "delivered_by" method itself; lane adapters-thin (row 35):
        # sent as given, the named block alone (the core takes the counts from it; deleted: named_counts' DICT)
        arg = cpp_name(p["name"], "parameter")
        out.append("")
        out.append("    /// Makes it with %s given as NAMED ARRAYS (Python's dict form), delivered to %s in the same "
                   "construction call (leave params.%s unset); the core checks both, in Python's words." % (
                       p["name"], m["name"], field_name(p["name"])))
        out.append("    %s(const Params &params, const std::vector<std::pair<std::string, Input>> &%s) : Model(%s, "
                   "params.pack(), %s, Input()) {}" % (cls, arg, cstr(e["name"]), arg))
    # lane A3-CPP (ABI 10): the class's Python name (mojolearn::load<%s>(path)) and a model of a state the core minted
    # (clone<%s>(), a model file's load), checked to be of this class (ABI 11: the class the core answers for the state)
    out.append("")
    out.append("    /// The Python class this C++ class wraps (a model file is loaded as it: mojolearn::load<%s>(path))." % cls)
    out.append("    static constexpr const char *python_class = %s;" % cstr(e["name"]))
    if e["model_file"] is not None:
        # W2-GEN T-CR (ABI 11, manifest "model_file" / "model_format"): the core's model file for this class, or none
        fmt = e.get("model_format")
        out.append("    /// Does the core serve this class's MODEL FILE (mojolearn_model_save / _load)? Its format tag, or "
                   "nullptr.")
        out.append("    static constexpr bool has_model_file = %s;" % ("true" if e.get("model_file") else "false"))
        out.append("    static constexpr const char *file_format = %s;" % (cstr(fmt) if isinstance(fmt, str) and fmt
                                                                          else "nullptr"))
        if not e.get("model_file"):
            # Python has no save for it: no model-file save here either (the block form, SavedModel, stays)
            out.append("    /// No model file for this class (Python has no save): save() gives the block form only.")
            out.append("    std::vector<unsigned char> save_bytes() = delete;")
            out.append("    void save(const std::string &path) = delete;")
            out.append("    SavedModel save() { return Model::save(); }")
    out.append("    /// A model of a state the core made for the caller (clone<%s>(), mojolearn::load<%s>), of this class." % (
        cls, cls))
    out.append("    explicit %s(detail::Adopted adopted) { adopt(std::move(adopted), python_class); }" % cls)
    for ce, method in e.get("cpp_constructors") or []:
        # lane wire-gen (C56): Python's classmethod constructor, made by the ENTRY's name (its own params and checks)
        try:
            ident = cpp_name(method, "constructor")
            claim("class %s" % cls, names, ident, "constructor %s" % ce["name"])
        except Refused as why:
            out.append("    // LEFT: %s: %s" % (ce["name"], comment(why)))
            continue
        out.append("")
        out.append("    /// Python's %s.%s(...): %s Its keywords (Python's names; the core checks them): %s." % (
            cls, method, comment(ce.get("doc", "")), ", ".join(p["name"] for p in ce["params"]) or "none"))
        out.append("    static %s %s(const Keywords &keywords = Keywords()) {" % (cls, ident))
        out.append("        return %s(detail::made_by_name(%s, keywords));" % (cls, cstr(ce["name"])))
        out.append("    }")
    if e.get("construct_with"):
        # nn3 (construct_with): made by name, then the named method takes the named arrays as its array block
        na = next((p["name"] for p in e["params"] if p.get("reading") == "named_arrays"), "arrays")
        out.append("")
        # ABI 14 (lane adapters2; core-state row 28): the named arrays are the construction's block, ONE call
        out.append("    /// Makes it with %s (Python's dict of arrays by name, delivered to %s in the same call); the core "
                   "checks both, in Python's words." % (na, e["construct_with"]))
        out.append("    %s(const Params &params, const std::vector<std::pair<std::string, Input>> &%s) : Model(%s, "
                   "params.pack(), %s, Input()) {}" % (cls, cpp_name(na, "parameter"), cstr(e["name"]),
                                                      cpp_name(na, "parameter")))
    # lane FIX-TEMPLATES: a method or attribute C++ cannot name or map is LEFT with its reason, never a raise
    for m, form in e["cpp_methods"]:
        if by_data and m is data_fit:
            continue  # its constructor runs it (construct_input data)
        out.append("")
        lazy = iterated_cpp(e, m)
        if lazy is not None:
            # lane adapters-thin (leftover, manifest "iterated": LeavePOut.split over split_window): the whole-answer
            # method private, the public one Python's generator as C++ walks it (Windows: one window call per `chunk`)
            try:
                hidden_m = dict(m, public=m["public"] + "_all")
                out += ["private:"] + method_lines(e, cls, hidden_m, form, names) + ["public:"]
                out += lazy_lines(cls, m, lazy, names)
            except (Refused, KeyError) as why:
                if left_classes is not None:
                    left_classes.add((e["name"], m["name"]))
                out.append("    // LEFT: %s.%s: %s" % (e["name"], m["name"], comment(why)))
            continue
        try:
            mlines = method_lines(e, cls, m, form, names)
            if mlines and not mlines[0].startswith("private:"):
                # lane forms-a round 2: the method keys' doc lines (x_rank4, fit_keywords_of, exog_rows)
                mlines = method_forms_doc(m) + mlines
            out += mlines
            if (m.get("sparse") or {}).get("output") in ("same", "csr") and form != "admit":
                # lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): the overload for a SparseMatrix X,
                # answered in CSR form (Model::call_sparse reads the RESULT's parts; X's structure when the core keeps it)
                lit = method_literal(m, form).replace(FORMS[m["output"]["form"]], "MOJOLEARN_OUTPUT_RESULT", 1)
                out += ["",
                        "    /// %s of a SparseMatrix X: the answer in CSR form (same_structure: X's own indices and "
                        "indptr)." % m["public"],
                        "    SparseResult %s(const SparseMatrix &X, const Keywords &keywords = {}) {" % method_name(m),
                        "        return call_sparse(%s, X, keywords);" % lit,
                        "    }"]
        except (Refused, KeyError) as why:
            if left_classes is not None:
                left_classes.add((e["name"], m["name"]))
            out.append("    // LEFT: %s.%s: %s" % (e["name"], m["name"], comment(why)))
    for a, form, element in e["cpp_attributes"]:
        out.append("")
        if form == "keyed_states":
            # (the keys' C++ type from the keys attribute's dtype: lane adapters-thin, plan "keyed_states")
            a = dict(a, _keyed_cpp=keyed_state_cpp(a, e.get("attributes") or []))
        try:
            out += attribute_lines(cls, a, form, element, names)
        except (Refused, KeyError) as why:
            out.append("    // LEFT: %s.%s: %s" % (e["name"], a["name"], comment(why)))
    out.append("};")
    return out


def estimators_hpp(plans, top, left_classes=None):
    plans = _plans_of(plans)
    estimators, left = cpp_offered(plans)
    words = plans["words"]
    left_classes = set() if left_classes is None else left_classes
    out = ["// SPDX-License-Identifier: Apache-2.0", HEAD,
           "// The estimator classes of the C++ adapter (tools/ops/adapter_templates/cpp_template.py). Regenerate with",
           "// python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang cpp.", "//"]
    out += plan.header_lines(left, "//")
    out += ["#ifndef MOJOLEARN_CPP_ESTIMATORS_HPP", "#define MOJOLEARN_CPP_ESTIMATORS_HPP", "",
            "#include <cstdint>", "#include <optional>", "#include <string>", "#include <string_view>",
            "#include <vector>", "",
            '#include "mojolearn.hpp"', "", "namespace mojolearn {", "",
            "namespace generated {",
            "/// The estimator schema and C API version these wrappers were generated from (capi/mojolearn_api.json).",
            "inline constexpr std::int64_t schema_hash = %s;" % cint(words["schema_hash"]),
            "inline constexpr std::int64_t abi_version = %d;" % int(words["abi_version"]),
            "/// The Mojolearn package version these wrappers were generated with (the manifest's \"package_version\").",
            "inline constexpr std::string_view package_version = %s;" % cstr(str(words["package_version"] or "")),
            "static_assert(schema_hash == static_cast<std::int64_t>(MOJOLEARN_SCHEMA_HASH),",
            '              "estimators.hpp was generated from another estimator schema than capi/mojolearn_estimators.h:'
            ' regenerate (python3 tools/ops/gen_adapters.py --lang cpp)");',
            "static_assert(abi_version == MOJOLEARN_CORE_ABI_VERSION,",
            '              "estimators.hpp was generated for another C API version than capi/mojolearn_core.h");',
            "} // namespace generated", ""]
    # lane wire-gen (C56): "<Class>.<method>" is the static member `<Class>::<method>(keywords)` (class_lines)
    constructors = {}
    for e in [x for x in estimators if x["constructs"]]:
        cls_name, method = e["constructs"]
        constructors.setdefault(cls_name, []).append((e, method))
    estimators = [x for x in estimators if not x["constructs"]]
    for cls_name in constructors:
        if cls_name not in {x["name"] for x in estimators}:
            for e, _ in constructors[cls_name]:
                out.append("// LEFT: %s: its class %s has no C++ class in this file" % (e["name"], cls_name))
    for e in estimators:
        e["cpp_constructors"] = constructors.get(e["name"], [])
        # lane FIX-TEMPLATES: a class C++ cannot name or map is LEFT with its reason (no conformance row), never a raise
        try:
            out += class_lines(e, top, left_classes)
        except (Refused, KeyError) as why:
            left_classes.add(e["name"])
            out.append("// LEFT: %s: %s" % (e["name"], comment(why)))
        out.append("")
    out += ["} // namespace mojolearn", "", "#endif // MOJOLEARN_CPP_ESTIMATORS_HPP"]
    return "\n".join(out) + "\n"


# ---- functions ----------------------------------------------------------------------------------------------------

def function_reason(f):
    """Why C++ does not offer function `f` in this pass, or None."""
    if f.get("c_pending"):
        return "C path: %s" % f["c_pending"]
    inplace = [a["name"] for a in f.get("arrays", []) if a.get("inplace")]
    if inplace:
        return "writes %s in place: the C++ runtime passes arrays read-only in this pass" % ", ".join(inplace)
    return None


def namespace_path(module, what):
    """The C++ namespace names of a public module path ("" the top level: none)."""
    return [cpp_name(part, "%s module part" % what) for part in module.split(".")] if module else []


def module_scope(module, what, top, scopes):
    """(namespace path, scope name, the scope's names table) of a module, each namespace claimed in its parent once
    (a module's namespace meeting a class, function or constant of the same name is refused)."""
    path = namespace_path(module, what)
    names, scope = top, "mojolearn"
    for depth, part in enumerate(path):
        word = "the namespace of module %s" % ".".join(module.split(".")[:depth + 1])
        if part in names and names[part] != word:
            raise Refused("cpp_template: namespace %s (module %s) meets %s in %s" % (part, module, names[part], scope))
        names[part] = word
        scope = scope + "::" + part
        names = scopes.setdefault(scope, {n: "the name %s, which the generated code uses" % n
                                          for n in SCOPE_RESERVED})
    return path, scope, names


def python_signature(f):
    """The Python signature's text (documentation)."""
    params = {p["name"]: p for p in f["params"]}
    arrays = {a["name"]: a for a in f["arrays"]}
    parts, star = [], False
    for s in f["signature"]:
        if s["keyword_only"] and not star:
            parts.append("*")
            star = True
        if s["array"]:
            parts.append(s["name"] + ("=None" if arrays[s["name"]].get("optional") else ""))
        else:
            p = params[s["name"]]
            parts.append(p["name"] if p.get("required") else "%s=%s" % (p["name"], py_literal(p.get("default"))))
    return "%s(%s)" % (f["name"], ", ".join(parts))


def function_lines(f, scope_names, scope, mode=None):
    """The C++ wrapper of one function. A "tree_filled" function (digest(value)) is written twice (`mode` "array": the
    source array as an Input; then "tree": any other value as ONE TREE, a Value): the name and the params struct are
    claimed by the first."""
    if f["tree_filled"] and mode is None:
        return (function_lines(f, scope_names, scope, "array") + [""] +
                function_lines(f, scope_names, scope, "tree"))
    name = cpp_name(f["name"], "function")
    if mode != "tree":
        claim(scope, scope_names, name, "function %s" % f["path"])
    struct = None
    out = []
    for p in f["params"]:
        if reading(p) == "param_grid":
            raise Refused("cpp_template: function %s takes a param_grid (%s): the C function call has no grid entry"
                          % (f["path"], p["name"]))
    # W2-GEN T-CR (manifest "dst_of", Python's out=): such a parameter is the caller's Output for that output, passed
    # as its dst, never a named value
    dst_params = [p for p in f["params"] if p.get("dst_of")]
    # lane adapters-thin (row 6, plan "tree_filled": digest(value)): (source array, structure param, items array). The
    # function is written twice: the source ARRAY as itself (an Input), and any other value as ONE TREE (a Value, the
    # runtime's one tree packer: Value::tree_of) under the structure param, its arrays (Value::array_item) as the items
    # list. (Deleted: DigestValue and the structure encoder detail::digest_parts.)
    filled = f["tree_filled"]
    filled_params = {filled[1]} if filled else set()
    value_params = [p for p in f["params"] if not p.get("dst_of") and p["name"] not in filled_params]
    if value_params:
        struct = cpp_name(f["name"] + "_params", "function params struct")
        if mode != "tree":
            claim(scope, scope_names, struct, "the params struct of function %s" % f["path"])
            out.append("/// The parameters of %s (Python's names); a field left unset is not sent: the core's default "
                       "applies." % f["name"])
            out += params_struct(f, value_params, struct, "", "%s::%s" % (scope, struct))
            out.append("")
    arrays = {a["name"]: a for a in f["arrays"]}
    in_signature = [s["name"] for s in f["signature"] if s["array"]]
    order = in_signature + [a["name"] for a in f["arrays"] if a["name"] not in in_signature]
    if filled:
        # the array form sends the source array alone; the tree form sends the items list (the value's arrays) alone
        order = [a for a in order if a == (filled[0] if mode == "array" else filled[2])]
    # (the wrapper's own locals; its outputs are `answer`, so Python's out= keeps its own name `out`)
    # lane adapter-fix (2026-12-06; the Go adapter's compile failed on train_test_split's `arrays`, which met its
    # wrapper's local): THE ARGUMENT RULE. An argument of a manifest name that meets one of the wrapper's own names (its
    # locals, its `params` and `keywords`, the function's and its params struct's names) or a name its signature and body
    # use (SCOPE_RESERVED: Input, Output, Outputs, Keywords, detail, std, ...) takes a trailing "_" (as a keyword does),
    # repeated until free: it was refused before, so train_test_split was not offered in C++. C++ passes arguments by
    # position: the escaped name is the documentation's only.
    params, optional_seen, local = [], False, {"table": 1, "names": 1, "arrays": 1, "values": 1, "answer": 1,
                                                "keywords": 1, "params": 1, "keys": 1, "item": 1, "count": 1, name: 1}
    local.update({n: 1 for n in SCOPE_RESERVED})
    if struct:
        local[struct] = 1
    # W2-GEN T-CR (manifest "list" / "named": an ARRAY LIST): the caller gives several arrays; the C call repeats the
    # array key once per item, in order ("<list>.<name>" per item of a named list)
    listed = any(arrays[a].get("list") or arrays[a].get("named") for a in order)
    argname = {}
    local["tree_"] = 1
    tree_arg = None
    if mode == "tree":
        # the value of any structure as ONE TREE (Value::tree_of: a nested value as it is, a leaf as a one-node tree)
        tree_arg = free_argument(cpp_name(filled[0], "array"), local)
        local[tree_arg] = 1
        params.append("const Value &%s" % tree_arg)
    for a in order:
        if mode == "tree" and a == filled[2]:
            argname[a] = "tree_.tree_items()"  # (the tree's arrays, in its ARRAY nodes' index order)
            continue
        arg = free_argument(cpp_name(a, "array"), local)
        local[arg] = 1
        argname[a] = arg
        spec = arrays[a]
        if mode == "array" and a == filled[0]:
            params.append("const Input &%s" % arg)
            continue
        if spec.get("named"):
            kind = "const std::vector<std::pair<std::string, Input>> &"
            empty = "{}"
        elif spec.get("list"):
            kind = "const std::vector<Input> &"
            empty = "{}"
        else:
            kind, empty = "const Input &", "Input()"
        if spec.get("optional") or optional_seen:
            params.append("%s%s = %s" % (kind, arg, empty))
            optional_seen = True
        else:
            params.append("%s%s" % (kind, arg))
    if struct:
        params.append("const %s &params = %s()" % (struct, struct))
    outs = []
    for p in dst_params:
        arg = free_argument(cpp_name(p["name"], "out= parameter"), local)
        local[arg] = 1
        params.append("const Output *%s = nullptr" % arg)
        outs.append("{%s, %s}" % (cstr(p["dst_of"]), arg))
    params.append("const Keywords &keywords = Keywords()")
    outputs = f["outputs"]
    given = ", {%s}" % ", ".join(outs) if outs else ""
    one = outputs[0] if len(outputs) == 1 and not outputs[0].get("conditional") else None
    written = (" (given out=, it is written there and the array returned is empty)" if one is not None
               and any(p["dst_of"] == one["name"] for p in dst_params) else "")
    if one is not None and one["kind"] == "scalar":
        ret, tail = "double", "    return answer.scalar(std::size_t{0});"
        returns = "the number %s" % one["name"]
    elif one is not None and (one["kind"] == "state" or str(one.get("dtype")).upper() == "ESTIMATOR"):
        # ABI 11 (a function Python returns an estimator from: from_nmtran, check_cv, get_scorer): NEW states the caller
        # owns, as models of their own classes (an AnyArray of their handles would leave them unowned)
        ret, tail = "std::vector<Estimator>", "    return answer.take_models(%s);" % cstr(one["name"])
        returns = "the new models %s (each of its own class)" % one["name"]
    elif one is not None and one["kind"] in ("array", "data") and str(one.get("dtype")).upper() == "TEXT":
        ret, tail = "std::vector<std::string>", "    return answer.texts(%s);" % cstr(one["name"])
        returns = "the texts %s" % one["name"]
    elif one is not None and one["kind"] in ("array", "data") and not one.get("list") and not one.get("sparse"):
        ret, tail = "AnyArray", "    return answer.take(0);"
        returns = "the array %s (%s %s)%s" % (one["name"], one.get("dtype"), one.get("shape"), written)
    elif not outputs:
        ret, tail = "void", "    (void)answer;"
        returns = "nothing"
    else:
        ret, tail = "Outputs", "    return answer;"
        sizes = set(f.get("sizes_outputs") or [])
        returns = "the outputs by name: %s" % ", ".join(
            "%s (%s%s%s)" % (o["name"], o["kind"], ", when given" if o.get("conditional") else "",
                             ", nested: Outputs::nested" if o.get("nested") and kept_container(o) is None else "")
            for o in outputs if o["name"] not in sizes)
    if mode == "array" and not dst_params:
        # thin2-g1 (thin-g1 audit doubt): the TREE overload, which the array overload calls for a non-numeric array, is
        # declared HERE at namespace scope (inline, no default arguments: its definition just below adds them), so the
        # call needs no block-scope function declaration (an inline function cannot be declared at block scope)
        out.append("inline %s %s(const Value &, %sconst Keywords &);" % (ret, name,
                                                                         "const %s &, " % struct if struct else ""))
    out.append("/// %s" % comment(f["doc"]))
    out.append("/// Python: %s. Returns %s.%s" % (python_signature(f), returns, renamed_note(f["name"], name)))
    out.append("inline %s %s(%s) {" % (ret, name, ", ".join(params)))
    # adapters4 (genfix4 G4-1): an output of one RESULT field per key (Outputs::fields)
    by_key = (", {%s}" % ", ".join(cstr(n) for n in f["by_key_outputs"])) if f["by_key_outputs"] else ""
    if f["follows"]:
        # adapters4 (wire6 W6-6): an output allocated in its input's dtype when that is float64 (matmul's product)
        by_key = "%s, {%s}" % (by_key or ", {}", ", ".join("{%s, %s}" % (cstr(o), cstr(i)) for o, i in f["follows"]))
    forms = function_forms_cpp(f)
    if forms:
        # lane forms-a (plan.container_of): outputs in a container (Entry::items / rows) or cut by their lengths
        # (Entry::parts), presented once per call (FunctionTable::apply_forms)
        if not f["follows"]:
            by_key = "%s, {}" % (by_key or ", {}")
        by_key += ", {%s}" % ", ".join(forms)
    out.append("    static const detail::FunctionTable table(%s%s);  // found once per process" % (cstr(f["path"]),
                                                                                                by_key))
    if mode == "array" and not dst_params:
        # thin-g1 audit: only a float32 / float64 / int32 / int64 array is the source's own array path (Python's, the
        # Rust and Go runtimes'); any other array (a bool one) is ONE ARRAY node of a TREE, as it was before the lane
        src = argname[filled[0]]
        out.append("    if (%s.dtype() != MOJOLEARN_DTYPE_F32 && %s.dtype() != MOJOLEARN_DTYPE_F64 && "
                   "%s.dtype() != MOJOLEARN_DTYPE_I32 && %s.dtype() != MOJOLEARN_DTYPE_I64) {" % ((src,) * 4))
        # (the TREE overload: declared above the array overload, defined just below it)
        out.append("        return %s(Value::array_item(%s)%s, keywords);" % (name, src, ", params" if struct else ""))
        out.append("    }")
    if mode == "tree":
        # ONE TREE of the value (held for the call: the pack borrows its node words), its arrays the items list
        out.append("    const Value tree_ = Value::tree_of(%s);" % tree_arg)
    if order and listed:
        # one key and view per item, built once per call (a named item's key "<list>.<name>" kept beside it)
        out.append("    std::vector<const char *> names;")
        out.append("    std::vector<Input> arrays;")
        out.append("    std::vector<std::string> keys;")
        sizes = []
        for a in order:
            arg = argname[a]
            sizes.append("%s.size()" % arg if arrays[a].get("list") or arrays[a].get("named") else "1")
        out.append("    const std::size_t count = %s;" % " + ".join(sizes))
        out.append("    names.reserve(count);")
        out.append("    arrays.reserve(count);")
        out.append("    keys.reserve(count);  // no reallocation: each key's c_str stays put")
        for a in order:
            arg = argname[a]
            if arrays[a].get("named"):
                out.append("    for (const auto &item : %s) {" % arg)
                out.append("        keys.push_back(std::string(%s) + \".\" + item.first);" % cstr(a))
                out.append("        names.push_back(keys.back().c_str());")
                out.append("        arrays.push_back(item.second);")
                out.append("    }")
            elif arrays[a].get("list"):
                out.append("    for (const Input &item : %s) {" % arg)
                out.append("        names.push_back(%s);" % cstr(a))
                out.append("        arrays.push_back(item);")
                out.append("    }")
            else:
                out.append("    names.push_back(%s);" % cstr(a))
                out.append("    arrays.push_back(%s);" % arg)
    elif order:
        out.append("    static const char *const names[] = {%s};" % ", ".join(cstr(a) for a in order))
        out.append("    const Input arrays[] = {%s};" % ", ".join(argname[a] for a in order))
    if struct:
        out.append("    detail::Pack values = params.pack();")
    else:
        out.append("    detail::Pack values;")
    out.append("    values.add_all(keywords);")
    if mode == "tree":
        out.append("    values.add(%s, tree_);" % cstr(filled[1]))
    if order and listed:
        out.append("    Outputs answer = table.call(names.data(), arrays.data(), arrays.size(), values%s);" % given)
    elif order:
        out.append("    Outputs answer = table.call(names, arrays, %d, values%s);" % (len(order), given))
    else:
        out.append("    Outputs answer = table.call(nullptr, nullptr, 0, values%s);" % given)
    out.append(tail)
    out.append("}")
    out += record_overload(f, name, ret, order, arrays, argname, params, filled, listed)
    return out


def record_overload(f, name, ret, order, arrays, argname, params, filled, listed):
    """lane forms-a (parity-large-a W-b, THE RECORD SENT AS ITS PARTS; the manifest's "part_of"): an overload taking
    the whole argument as a RECORD (read_smiles' Outputs), forwarding each part it holds (detail::record_part) and no
    whole; every other argument as the main overload's. None for a function with no parts (or a filled / listed one)."""
    wholes = [a for a in order if any(arrays[p].get("part_of") == a for p in order)]
    if not wholes or filled or listed:
        return []
    whole = wholes[0]
    parts = [p for p in order if arrays[p].get("part_of") == whole]
    formals, args = [], []
    for a, formal in zip(order, params):
        if a in parts:
            args.append("detail::record_part(%s, %s)" % (argname[whole], cstr(a)))
        elif a == whole:
            formals.append("const Outputs &%s" % argname[whole])
            args.append("Input()")
        else:
            formals.append(formal)
            args.append(argname[a])
    # the params struct, out= outputs and keywords follow the arrays in `params`, in order
    for formal in params[len(order):]:
        formals.append(formal)
        args.append(formal.split("=")[0].split("&")[-1].split("*")[-1].strip())
    # (a record argument has no default: the overload is chosen by it; a later argument keeps its default)
    call = "%s(%s)" % (name, ", ".join(args))
    return ["/// %s with `%s` given as a RECORD of its parts (%s: read_smiles' outputs), each part it holds sent "
            "under its name and the whole not given." % (name, whole, ", ".join(parts)),
            "inline %s %s(%s) {" % (ret, name, ", ".join(formals)),
            "    %s%s;" % ("" if ret == "void" else "return ", call), "}"]


def open_namespaces(path):
    return ["namespace %s {" % part for part in path]


def close_namespaces(path):
    return ["} // namespace %s" % part for part in reversed(path)]


def functions_hpp(plans, top, scopes, left_functions=None):
    plans = _plans_of(plans)
    offered, left = [], []
    for f in plans["functions"]:
        reason = function_reason(f)
        if reason:
            left.append((f["path"], None, reason))
        else:
            offered.append(f)
    out = ["// SPDX-License-Identifier: Apache-2.0", HEAD,
           "// The public functions of the C++ adapter, one namespace per module (tools/ops/adapter_templates/"
           "cpp_template.py). Each",
           "// finds its function ONCE per process by its path (mojolearn_function_find) and calls it by id.", "//"]
    out += plan.header_lines(left, "//")
    out += ["#ifndef MOJOLEARN_CPP_FUNCTIONS_HPP", "#define MOJOLEARN_CPP_FUNCTIONS_HPP", "",
            "#include <cstddef>", "#include <cstdint>", "#include <optional>", "#include <string>",
            "#include <utility>", "#include <vector>", "", '#include "mojolearn.hpp"', "",
            "static_assert(%s == static_cast<std::int64_t>(MOJOLEARN_SCHEMA_HASH)," % cint(plans["words"]["schema_hash"]),
            '              "functions.hpp was generated from another schema than capi/mojolearn_estimators.h: '
            'regenerate (python3 tools/ops/gen_adapters.py --lang cpp)");', "", "namespace mojolearn {"]
    if not offered:
        out.append("// (the manifest serves no function yet)")
    # lane wire-gen (G0 "result_class"): Python's result class of a function's RESULT, an alias of Outputs (its fields by
    # name; a part's fields at(part, field)), declared once per class in namespace mojolearn
    classes = []
    for f in offered:
        rc = f.get("result_class")
        if not isinstance(rc, dict) or rc.get("name") in classes:
            continue
        try:
            ident = cpp_name(rc.get("name"), "result class")
            claim("namespace mojolearn", top, ident, "the result class %s" % rc.get("name"))
        except Refused as why:
            out.append("// LEFT: the result class %s: %s" % (rc.get("name"), comment(why)))
            continue
        classes.append(rc["name"])
        out += ["/// Python's %s: the outputs of %s by name." % (rc["name"], f["path"]),
                "using %s = Outputs;" % ident]
    for f in offered:
        # lane FIX-TEMPLATES: a function C++ cannot name or map is LEFT with its reason (its conformance entry a skip),
        # never a raise
        try:
            path, scope, names = module_scope(f["module"], "function %s" % f["path"], top, scopes)
            body = function_lines(f, names, scope)
        except (Refused, KeyError) as why:
            if left_functions is not None:
                left_functions.add(f["path"])
            out += ["", "// LEFT: %s: %s" % (f["path"], comment(why))]
            continue
        out.append("")
        out += open_namespaces(path)
        out.append("")
        out += body
        out.append("")
        out += close_namespaces(path)
        if f["path"] == "check" and not f.get("module"):
            # genfix3 G3-3: the check of a RESULT OBJECT (Python's OptimizeResult ... .check()): estimator None and the
            # result object's class name; the core's report says why nothing is compared, in its words
            claim("namespace mojolearn", top, "check_result_object", "the check of a result object")
            out += ["", "/// The check of a result object of class `result_class` (Python's result.check()): nothing is "
                        "compared; the core's report says why, in its words.",
                    "inline AnyArray check_result_object(const std::string &result_class) {",
                    "    check_params params_;", "    params_.estimator = Value();",
                    "    params_.result_class = Value(result_class);", "    return check(Input(), {}, params_);", "}"]
    out += verify_hpp(plans["verify"], top)
    out += ["", "} // namespace mojolearn", "", "#endif // MOJOLEARN_CPP_FUNCTIONS_HPP"]
    return "\n".join(out) + "\n"


def verify_hpp(verify, top):
    """ABI 12 (lane CORE-VERIFY): `mojolearn::verify(tamper)` and `mojolearn::verify_coverage()`, from the manifest's
    "verify" tables: one call each (cpp/include/mojolearn/mojolearn.hpp `detail::verify_columns`: the C call under the
    process lock, the RESULT's fields read by name), one struct row per lane, the outcome and kind codes as the
    manifest's words. Nothing is compared or hashed here. [] for a manifest without the tables."""
    if not verify:
        return []
    for name in ("verify", "verify_coverage", "VerifyRow", "VerifyCoverageRow"):
        if name in top:
            raise Refused("the generated %s and %s share a name" % (name, top[name]))
        top[name] = "the core verify (manifest \"verify\")"

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise Refused("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "{%s}" % ", ".join(json.dumps(w) for w, _ in ordered), len(ordered)

    outcomes, n_outcomes = words(verify["outcomes"])
    kinds, n_kinds = words(verify["kinds"])
    out = ["", "// ---- THE CORE VERIFY (ABI 12; the manifest's \"verify\" tables; mojolearn.hpp detail::verify_columns)", "",
           "namespace detail {",
           "inline std::string verify_word(std::int64_t code, bool outcome) {",
           "    static const char *const outcomes[%d] = %s;" % (n_outcomes, outcomes),
           "    static const char *const kinds[%d] = %s;" % (n_kinds, kinds),
           "    const std::int64_t n = outcome ? %d : %d;" % (n_outcomes, n_kinds),
           "    if (code < 0 || code >= n) return \"unknown\";",
           "    return outcome ? outcomes[code] : kinds[code];",
           "}",
           "} // namespace detail", ""]
    for func, struct, fields, coverage, doc in (
            ("verify", "VerifyRow", verify["report"], False,
             ["/// Verify this library's bits: every estimator and function lane of the core's verify runs on its small",
              "/// fixture, and the core compares its digest with the one reference recorded for the lane (the same on",
              "/// every device in identical mode). With `tamper`, each lane's first input word is changed by one unit in",
              "/// its last place first. One row per lane; `outcome` is \"matched\", \"differs\", \"owed\", \"refused\",",
              "/// \"not_on_column\" or \"unstable\". Only \"matched\" is a pass: an \"owed\" lane has no recorded reference yet, so",
              "/// it is not verified."]),
            ("verify_coverage", "VerifyCoverageRow", verify["coverage"], True,
             ["/// Which estimators and functions the verify covers: one row per estimator and function, whether it has",
              "/// a verify lane, a fixture, a digest and a recorded reference, and why it has no lane."])):
        out += ["/// One row of mojolearn::%s()." % func, "struct %s {" % struct]
        for name, kind in fields:
            ctype = ("std::string" if kind == "text" or name in ("kind", "outcome")
                     else ("bool" if coverage else "std::int64_t"))
            out.append("    %s %s;" % (ctype, cpp_name(name, "verify row field")))
        out += ["};", ""]
        out += doc
        out.append("inline std::vector<%s> %s(%s) {" % (struct, func, "" if coverage else "bool tamper = false"))
        flags = "0" if coverage else "tamper ? %d : 0" % verify["tamper"]
        out.append("    const std::vector<detail::VerifyColumn> c = detail::verify_columns(%s, %s, {%s});" % (
            "true" if coverage else "false", flags, ", ".join(json.dumps(n) for n, _ in fields)))
        first = "c[0].texts.size()" if fields[0][1] == "text" else "c[0].ints.size()"
        out += ["    std::vector<%s> rows(%s);" % (struct, first),
                "    for (std::size_t i = 0; i < rows.size(); i++) {"]
        for k, (name, kind) in enumerate(fields):
            if kind == "text":
                value = "i < c[%d].texts.size() ? c[%d].texts[i] : std::string()" % (k, k)
            else:
                word = "c[%d].ints.size() > i ? c[%d].ints[i] : -1" % (k, k)
                if name == "outcome":
                    value = "detail::verify_word(%s, true)" % word
                elif name == "kind":
                    value = "detail::verify_word(%s, false)" % word
                elif coverage:
                    value = "(%s) > 0" % word
                else:
                    value = "%s" % word
            out.append("        rows[i].%s = %s;" % (cpp_name(name, "verify row field"), value))
        out += ["    }", "    return rows;", "}", ""]
    return out


# ---- constants --------------------------------------------------------------------------------------------------

def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


CONSTANT = "::mojolearn::detail::Constant"


class ConstantTree:
    """The helper arrays of the generic constant form (a tree of constexpr mojolearn::detail::Constant nodes), declared
    in namespace mojolearn::detail and named fully qualified wherever they are used."""

    def __init__(self):
        self.lines = []
        self.count = 0

    def node(self, v, what):
        """The C++ expression of one node; children are written first as helper arrays in namespace detail."""
        if v is None:
            return "%s::none()" % CONSTANT
        if isinstance(v, bool):
            return "%s::boolean(%s)" % (CONSTANT, "true" if v else "false")
        if is_int(v):
            return "%s::integer(%s)" % (CONSTANT, cint(v))
        if isinstance(v, float):
            return "%s::number(%s)" % (CONSTANT, cdouble(v, what))
        if isinstance(v, str):
            return "%s::text(%s)" % (CONSTANT, cstr(v))
        if isinstance(v, list):
            if not v:
                return "%s::list(nullptr, 0)" % CONSTANT
            items = [self.node(x, what) for x in v]
            name = self.fresh()
            self.lines.append("inline constexpr Constant %s[] = {%s};" % (name, ", ".join(items)))
            return "%s::list(::mojolearn::detail::%s, %d)" % (CONSTANT, name, len(v))
        if isinstance(v, dict):
            if not v:
                return "%s::dict(nullptr, nullptr, 0)" % CONSTANT
            items = [self.node(x, what) for x in v.values()]
            name, keys = self.fresh(), self.fresh()
            self.lines.append("inline constexpr Constant %s[] = {%s};" % (name, ", ".join(items)))
            self.lines.append("inline constexpr std::string_view %s[] = {%s};" % (
                keys, ", ".join(cstr(str(k)) for k in v.keys())))
            return "%s::dict(::mojolearn::detail::%s, ::mojolearn::detail::%s, %d)" % (CONSTANT, name, keys, len(v))
        raise Refused("cpp_template: %s holds %r, which has no C++ constant form" % (what, v))

    def fresh(self):
        self.count += 1
        return "constant_%d" % self.count


def constant_decl(c, tree):
    """(the C++ declaration of constant `c`, its type in words). Typed where one C++ type holds it: an int, a float,
    a bool, a str, a list of str, of ints or of numbers, a dict of str to int, float or str; anything else (nested,
    mixed, None inside) is a mojolearn::detail::Constant tree."""
    name = cpp_name(c["name"], "constant")
    v = [list(x) for x in c["value"]] if c.get("form") == "pairs" else c["value"]
    what = "constant %s.%s" % (c["module"], c["name"])
    if isinstance(v, bool):
        return "inline constexpr bool %s = %s;" % (name, "true" if v else "false")
    if is_int(v):
        return "inline constexpr std::int64_t %s = %s;" % (name, cint(v))
    if isinstance(v, float):
        return "inline constexpr double %s = %s;" % (name, cdouble(v, what))
    if isinstance(v, str):
        return "inline constexpr std::string_view %s = %s;" % (name, cstr(v))
    if isinstance(v, list) and not v:
        return "inline constexpr %s %s = %s::list(nullptr, 0);" % (CONSTANT, name, CONSTANT)
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return "inline constexpr std::array<std::string_view, %d> %s = {{%s}};" % (
            len(v), name, ", ".join(cstr(x) for x in v))
    if isinstance(v, list) and all(is_int(x) for x in v):
        return "inline constexpr std::array<std::int64_t, %d> %s = {{%s}};" % (len(v), name, ", ".join(
            cint(x) for x in v))
    if isinstance(v, list) and all(is_number(x) for x in v):
        return "inline constexpr std::array<double, %d> %s = {{%s}};" % (len(v), name, ", ".join(
            cdouble(x, what) for x in v))
    if isinstance(v, dict) and v and all(isinstance(k, str) for k in v):
        values = list(v.values())
        if all(is_int(x) for x in values):
            kind, show = "std::int64_t", cint
        elif all(is_number(x) for x in values):
            kind, show = "double", (lambda x: cdouble(x, what))
        elif all(isinstance(x, str) for x in values):
            kind, show = "std::string_view", cstr
        else:
            kind = None
        if kind:
            return "inline constexpr std::array<std::pair<std::string_view, %s>, %d> %s = {{%s}};" % (
                kind, len(v), name, ", ".join("{%s, %s}" % (cstr(k), show(x)) for k, x in v.items()))
    expr = tree.node(v, what)
    return "inline constexpr %s %s = %s;" % (CONSTANT, name, expr)


def constants_hpp(plans, top, scopes):
    tree = ConstantTree()
    by_module = {}
    for c in plans["constants"]:
        by_module.setdefault(c["module"], []).append(c)
    body = []
    for module, constants in by_module.items():
        # lane FIX-TEMPLATES: a module or constant C++ cannot name or hold is LEFT with its reason, never a raise
        try:
            path, scope, names = module_scope(module, "constant %s" % module, top, scopes)
        except Refused as why:
            body += ["", "// LEFT: the constants of module %s: %s" % (module, comment(why))]
            continue
        decls = []
        for c in constants:
            try:
                claim(scope, names, cpp_name(c["name"], "constant"), "constant %s.%s" % (module, c["name"]))
                decl = constant_decl(c, tree)
            except Refused as why:
                decls.append("// LEFT: %s.%s: %s" % (module, c["name"], comment(why)))
                continue
            decls.append("/// %s%s" % (comment(c["doc"]), renamed_note(c["name"], cpp_name(c["name"], "constant"))))
            decls.append(decl)
        body.append("")
        body += open_namespaces(path)
        body += decls
        body += close_namespaces(path)
    out = ["// SPDX-License-Identifier: Apache-2.0", HEAD,
           "// The public constants of the C++ adapter, one namespace per module (tools/ops/adapter_templates/"
           "cpp_template.py): typed",
           "// where one C++ type holds the value, else a mojolearn::detail::Constant tree (read with at(), [] and "
           "the accessors).",
           "#ifndef MOJOLEARN_CPP_CONSTANTS_HPP", "#define MOJOLEARN_CPP_CONSTANTS_HPP", "",
           "#include <array>", "#include <cstddef>", "#include <cstdint>", "#include <string_view>",
           "#include <utility>", "", '#include "mojolearn.hpp"', "", "namespace mojolearn {", "namespace detail {", "",
           "/// A constant of no single C++ type (a dict of mixed values, a list of lists): a constexpr tree of nodes.",
           "struct Constant {",
           "    enum class Kind { none, boolean, integer, number, text, list, dict };",
           "    Kind kind;",
           "    bool flag;",
           "    std::int64_t whole;",
           "    double real;",
           "    std::string_view word;",
           "    const Constant *items;",
           "    const std::string_view *keys;",
           "    std::size_t count;",
           "",
           "    static constexpr Constant none() { return {Kind::none, false, 0, 0.0, {}, nullptr, nullptr, 0}; }",
           "    static constexpr Constant boolean(bool b) { return {Kind::boolean, b, 0, 0.0, {}, nullptr, nullptr, 0}; "
           "}",
           "    static constexpr Constant integer(std::int64_t i) {",
           "        return {Kind::integer, false, i, static_cast<double>(i), {}, nullptr, nullptr, 0};",
           "    }",
           "    static constexpr Constant number(double d) { return {Kind::number, false, 0, d, {}, nullptr, nullptr, "
           "0}; }",
           "    static constexpr Constant text(std::string_view s) { return {Kind::text, false, 0, 0.0, s, nullptr, "
           "nullptr, 0}; }",
           "    static constexpr Constant list(const Constant *items, std::size_t n) {",
           "        return {Kind::list, false, 0, 0.0, {}, items, nullptr, n};",
           "    }",
           "    static constexpr Constant dict(const Constant *items, const std::string_view *keys, std::size_t n) {",
           "        return {Kind::dict, false, 0, 0.0, {}, items, keys, n};",
           "    }",
           "",
           "    /// Item k of a list or a dict (in its order); a refusal past the end.",
           "    const Constant &operator[](std::size_t k) const {",
           "        if (k >= count) throw Error(\"IndexError: mojolearn: constant index out of range\");",
           "        return items[k];",
           "    }",
           "    /// The value of key `key` of a dict.",
           "    const Constant &at(std::string_view key) const {",
           "        for (std::size_t k = 0; k < count && keys != nullptr; ++k) {",
           "            if (keys[k] == key) return items[k];",
           "        }",
           "        throw Error(\"KeyError: mojolearn: '\" + std::string(key) + \"'\");",
           "    }",
           "    std::size_t size() const noexcept { return count; }",
           "    bool is_none() const noexcept { return kind == Kind::none; }",
           "};", ""]
    out += tree.lines
    out += ["", "} // namespace detail"]
    out += body
    out += ["", "} // namespace mojolearn", "", "#endif // MOJOLEARN_CPP_CONSTANTS_HPP"]
    return "\n".join(out) + "\n"


# ---- the conformance cases ----------------------------------------------------------------------------------------

#: the skip kinds of capi/tests/conformance.json whose estimator the C library refuses by name (C29), and those with no
#: case at all (a SPEC value: no fit to replay), as the R template reads them
REFUSED_BY_NAME = ("c_pending", "unrouted")
WHOLE_SKIPS = REFUSED_BY_NAME + ("spec", "nested", "own_smoke")  # lanes E1a / W1C-GEN (gen_member_schema.py)
CONSTRUCT_KINDS = {"int", "float", "bool", "str", "None", "numbers", "array"}


def value_expr(kind, v, cols=None, what="a value"):
    """A conformance value as a mojolearn::Value expression. Lane FIX-TEMPLATES: the value is read as its kind first
    (offer.py `stated_value`: a function schema states kind int, value "3", the int 3 the refused call passes; kind
    bool, value "False", false); a value of no C++ form raises Refused, which every caller turns into a skip or a
    LEFT line."""
    v, why = plan.stated_value(kind, v)
    if why:
        raise Refused("cpp_template: conformance %s: %s" % (what, why))
    if kind == "array" and v and all(isinstance(row, list) for row in v):
        width = len(v[0])
        if not all(len(row) == width and all(is_number(x) for x in row) for row in v):
            raise Refused("cpp_template: conformance %s: an array value that is no matrix of numbers" % what)
        cols = cols or width
    if kind == "None" or (v is None and kind != "str"):
        return "mojolearn::Value(mojolearn::none)"
    if kind == "bool":
        return "mojolearn::Value(%s)" % ("true" if v else "false")
    if kind == "int":
        return "mojolearn::Value(std::int64_t(%s))" % cint(v)
    if kind == "float":
        return "mojolearn::Value(%s)" % cdouble(v, what)
    if kind == "str":
        return "mojolearn::Value(%s)" % cstr(v)
    if kind == "numbers":
        return "mojolearn::Value::numbers({%s})" % ", ".join(cdouble(x, what) for x in v)
    if kind == "array":
        if cols:
            flat = [x for row in v for x in row]
            return "mojolearn::Value::array({%s}, %d)" % (", ".join(cdouble(x, what) for x in flat), int(cols))
        return "mojolearn::Value::array({%s}, 0)" % ", ".join(cdouble(x, what) for x in v)
    raise Refused("cpp_template: conformance %s has kind %r, which the C++ replay does not know" % (what, kind))


def served_word(names, pending, name):
    if name not in names:
        return "Served::absent"
    return "Served::pending" if name in pending else "Served::served"


def column_case(entry, key):
    if not entry:
        return "ColumnCase{nullptr, nullptr, nullptr, nullptr}"
    side = entry[key]
    return "ColumnCase{%s, %s, %s, %s}" % (cstr(entry["param"]), cstr(entry["stage"]), cstr(str(side["value"])),
                                           cstr(side["text"]))


#: a function case's array dtype -> (C++ element type, the MOJOLEARN_DTYPE_* word), as gen_function_schema.py's
#: CASE_C_TYPES
FUNCTION_ARRAY_TYPES = {"F32": ("float", "MOJOLEARN_DTYPE_F32"), "F64": ("double", "MOJOLEARN_DTYPE_F64"),
                        "I32": ("std::int32_t", "MOJOLEARN_DTYPE_I32"), "I64": ("std::int64_t", "MOJOLEARN_DTYPE_I64"),
                        # lane AUDIT-W2-GEN (THE ONE dtype table): the byte / unsigned codes as their C++ types; a
                        # complex array's data is its (re, im) parts (float / double), viewed as std::complex by the
                        # runner; TEXT its values' UTF-8 bytes, each NUL-ended (gen_function_schema.py CASE_C_TYPES)
                        "U8": ("std::uint8_t", "MOJOLEARN_DTYPE_U8"), "U32": ("std::uint32_t", "MOJOLEARN_DTYPE_U32"),
                        "I8": ("std::int8_t", "MOJOLEARN_DTYPE_I8"), "C64": ("float", "MOJOLEARN_DTYPE_C64"),
                        "C128": ("double", "MOJOLEARN_DTYPE_C128"), "TEXT": ("unsigned char", "MOJOLEARN_DTYPE_TEXT")}
#: a case dtype name as its MOJOLEARN_DTYPE_* word (an expectation's "dtype"; BF16 included: it is only compared)
CASE_DTYPE_WORDS = dict({k: v[1] for k, v in FUNCTION_ARRAY_TYPES.items()}, BF16="MOJOLEARN_DTYPE_BF16")
#: a function case value's kind (gen_function_schema.py CASE_KINDS; lane AUDIT-W2-GEN: texts 12, integers 11)
FUNCTION_VALUE_KINDS = {"int", "float", "bool", "str", "None", "numbers", "texts", "integers"}


def number_literal(x, ctype, what):
    """A case number as a C++ literal of `ctype`: the JSON's number, or its words "inf" / "-inf" / "nan" (the
    function cases' spelling) as std::numeric_limits."""
    if isinstance(x, str):
        if ctype not in ("float", "double"):
            raise Refused("cpp_template: %s holds %r in an integer array" % (what, x))
        word = {"inf": "infinity()", "-inf": "infinity()", "nan": "quiet_NaN()"}.get(x)
        if word is None:
            raise Refused("cpp_template: %s holds the text %r, not a number" % (what, x))
        return "%sstd::numeric_limits<%s>::%s" % ("-" if x == "-inf" else "", ctype, word)
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise Refused("cpp_template: %s holds %r, not a number" % (what, x))
    if ctype == "std::int64_t":
        return cint(x)
    small = {"std::uint8_t": (0, 2 ** 8), "std::int8_t": (-(2 ** 7), 2 ** 7), "std::uint32_t": (0, 2 ** 32)}
    if ctype in small:
        v = int(x)
        if v != x or not small[ctype][0] <= v < small[ctype][1]:
            raise Refused("cpp_template: %s holds %r, outside %s" % (what, x, ctype))
        return "%s(%d)" % (ctype, v)
    if ctype == "std::int32_t":
        v = int(x)
        if v < -(2 ** 31) or v >= 2 ** 31:
            raise Refused("cpp_template: %s holds %d, outside int32" % (what, v))
        return "std::int32_t(%d)" % v
    v = float(x)
    if math.isinf(v) or math.isnan(v):
        return number_literal("nan" if math.isnan(v) else ("inf" if v > 0 else "-inf"), ctype, what)
    return repr(v) + ("f" if ctype == "float" else "")


def function_value_expr(v, what):
    """A function case value ({key, kind, number | integer | text | tuple}) as a mojolearn::Value expression."""
    kind = v.get("kind")
    if kind not in FUNCTION_VALUE_KINDS:
        raise Refused("cpp_template: %s has kind %r, which the C++ replay does not know" % (what, kind))
    if kind == "texts":
        # MOJOLEARN_VALUE_TEXTS (audit-p3-f4 S-SIG-CASE): Value::texts packs them once
        items = v.get("texts")
        if not isinstance(items, list) or not all(isinstance(s, str) for s in items):
            raise Refused("cpp_template: %s: a texts value gives its texts" % what)
        return "mojolearn::Value::texts({%s})" % ", ".join("std::string(%s)" % cstr(s) for s in items)
    if kind == "integers":
        # MOJOLEARN_VALUE_INTEGERS (audit-p3-f6b SN-INTS): every bit of each int64
        items = v.get("integers")
        if not isinstance(items, list) or not all(is_int(x) for x in items):
            raise Refused("cpp_template: %s: an integers value gives its integers" % what)
        return "mojolearn::Value::integers({%s})" % ", ".join("std::int64_t(%s)" % cint(x) for x in items)
    # lane FIX-TEMPLATES: each kind's own field read AS that kind (offer.py `stated_value`); one that does not read
    # as its kind raises Refused (the case is LEFT)
    field = {"int": "integer", "float": "number", "bool": "integer", "str": "text"}.get(kind)
    raw = v.get(field) if field else None
    if raw is None and kind in ("int", "bool"):
        raw = v.get("number", 0)
    if kind == "float" and isinstance(raw, str) and raw in ("inf", "-inf", "nan"):
        return "mojolearn::Value(double(%s))" % number_literal(raw, "double", what)
    if kind in ("int", "bool", "str", "float"):
        raw, why = plan.stated_value(kind,{"str": "", "float": 0.0}.get(kind) if raw is None else raw)
        if why:
            raise Refused("cpp_template: %s: %s" % (what, why))
    if kind == "None":
        return "mojolearn::Value(mojolearn::none)"
    if kind == "int":
        return "mojolearn::Value(std::int64_t(%s))" % cint(raw)
    if kind == "bool":
        return "mojolearn::Value(%s)" % ("true" if raw else "false")
    if kind == "str":
        return "mojolearn::Value(%s)" % cstr(raw)
    if kind == "float":
        return "mojolearn::Value(double(%s))" % number_literal(raw, "double", what)
    return "mojolearn::Value::numbers({%s})" % ", ".join(number_literal(x, "double", what) for x in v.get("tuple", []))


def function_conformance_lines(function_conformance, plans, left_functions=()):
    """The function cases of capi/tests/function_conformance.json as C++ data (lane P3-W1B's inline cases): helper
    arrays at namespace scope, then `function_entries()` (cpp/tests/conformance.cpp replays them). A function the C++
    adapter does not offer (`function_reason`: c_pending, or an array the core writes in place, which the runner's
    read-only case arrays cannot take) or that the manifest does not list is a SKIP with its reason, never called (lane
    AUDIT-A2-CPP; the R template skips the same). `required_arrays` (the manifest's non-optional arrays) lets the runner
    leave out, with its reason, the unknown keyword and the stated refusal of a function no succeeding case gives the
    arrays of (as the R runner does)."""
    entries = (function_conformance or {}).get("functions", [])
    by_path = {f["path"]: f for f in plans["functions"]}
    helpers, rows = [], []
    for i, entry in enumerate(entries):
        path = entry.get("function")
        if not isinstance(path, str):
            rows.append("    // LEFT: function_conformance entry %d: it names no function" % i)
            continue
        f = by_path.get(path)
        reason = entry.get("skip") or ("not in capi/mojolearn_api.json" if f is None else function_reason(f)) \
            or ("LEFT by functions.hpp (its LEFT line)" if path in left_functions else None)
        if reason:
            rows.append("    out.push_back(FunctionEntry{%s, %s, false, nullptr, false, nullptr, mojolearn::Value(), "
                        "nullptr, false, 0, {}});" % (cstr(path), cstr("not offered by the C++ adapter: %s" % reason)))
            continue
        required = sum(1 for a in f.get("arrays", []) if not a.get("optional"))
        cases = []
        # lane FIX-TEMPLATES: one case (or the stated refusal) C++ cannot pass is LEFT with its reason (a comment line
        # in function_entries()); the function's other cases still replay; never a raise
        for j, c in enumerate(entry.get("cases") or []):
            what = "function case %s #%d" % (path, j)
            mine = []
            try:
                pairs = []
                for v in c.get("values", []):
                    pairs.append("{%s, %s}" % (cstr(v["key"]),
                                               function_value_expr(v, "%s value %s" % (what, v["key"]))))
                values = ", ".join(pairs)
                arrays = []
                for k, a in enumerate(c.get("arrays", [])):
                    if a.get("dtype") not in FUNCTION_ARRAY_TYPES:
                        # BF16: C++17 has no bfloat16 element type (mojolearn::Input passes none): the case is LEFT
                        raise Refused("cpp_template: %s array %s has dtype %r, which no C++ element type holds"
                                      % (what, a.get("key"), a.get("dtype")))
                    ctype, word = FUNCTION_ARRAY_TYPES[a["dtype"]]
                    data = "nullptr"
                    if a.get("data") and a["dtype"] == "TEXT":
                        # the values' UTF-8 bytes, each NUL-ended, back to back (rows values, cols bytes)
                        data = "function_%d_%d_a%d" % (i, j, k)
                        raw = b"".join(s.encode("utf-8") + b"\0" for s in a["data"])
                        mine.append("inline constexpr unsigned char %s[] = {%s};" % (data, ", ".join(
                            str(b) for b in bytearray(raw))))
                    elif a.get("data"):
                        data = "function_%d_%d_a%d" % (i, j, k)
                        mine.append("inline constexpr %s %s[] = {%s};" % (ctype, data, ", ".join(
                            number_literal(x, ctype, "%s array %s" % (what, a["key"])) for x in a["data"])))
                    # lane AUDIT-W2-GEN: the case's "shape" (rank 0 .. 8, audit-p3-f6b SN-CASE-RANK); {} = rows x cols
                    shape = a.get("shape") if isinstance(a.get("shape"), list) else []
                    arrays.append("FunctionArray{%s, %s, %s, %s, %s, {%s}}" % (
                        cstr(a["key"]), word, cint(a["rows"]), cint(a.get("cols", 0)), data,
                        ", ".join("std::int64_t(%s)" % cint(e) for e in shape)))
                expects = []
                for k, x in enumerate(c.get("expect", [])):
                    # lane AUDIT-W2-GEN: a TEXT field's exact text (up to its first NUL), the field's dtype and shape
                    # are carried and checked (THE ONE LIST row 5, audit-p3-f4 S-SIG-CASE, audit-p3-f5 S7)
                    if x.get("dtype") and x["dtype"] not in CASE_DTYPE_WORDS:
                        raise Refused("cpp_template: %s expects %s of dtype %r" % (what, x.get("name"), x["dtype"]))
                    data = "nullptr"
                    if x.get("values"):
                        data = "function_%d_%d_e%d" % (i, j, k)
                        mine.append("inline constexpr double %s[] = {%s};" % (data, ", ".join(
                            number_literal(v, "double", "%s expect %s" % (what, x["name"])) for v in x["values"])))
                    shape = x.get("shape") if isinstance(x.get("shape"), list) else None
                    expects.append("FunctionExpect{%s, %s, %d, %s, %s, %s, %s, {%s}}" % (
                        cstr(x["name"]), data, len(x.get("values") or []),
                        number_literal(x.get("tolerance", 0.0), "double", "%s tolerance" % what),
                        cstr(x["text"]) if isinstance(x.get("text"), str) else "nullptr",
                        CASE_DTYPE_WORDS[x["dtype"]] if x.get("dtype") else "-1",
                        "true" if shape is not None else "false",
                        ", ".join("std::int64_t(%s)" % cint(e) for e in (shape or []))))
            except (Refused, ValueError, TypeError, KeyError) as why:
                rows.append("    // LEFT: %s: case %d (%s): %s" % (path, j, comment(c.get("source") or ""),
                                                                   comment(why)))
                continue
            helpers += mine
            cases.append("FunctionCase{%s, mojolearn::Keywords{%s}, {%s}, {%s}, %s}" % (
                cstr(str(c.get("source") or "")), values, ", ".join(arrays), ", ".join(expects),
                cstr(c["refusal"]) if c.get("refusal") else "nullptr"))
        r = entry.get("refusal")
        refusal = "false, nullptr, mojolearn::Value(), nullptr"
        if r:
            try:
                refusal = "true, %s, %s, %s" % (cstr(r["param"]), value_expr(r["kind"], r.get("value"), None,
                                                                             "%s refusal" % path), cstr(r["text"]))
            except Refused as why:
                rows.append("    // LEFT: %s: its stated refusal: %s" % (path, comment(why)))
        rows.append("    out.push_back(FunctionEntry{%s, nullptr, %s, %s,\n"
                    "                                %s,\n"
                    "                                %s, %d,\n"
                    "                                {%s}});" % (
                        cstr(path), "true" if entry.get("owes_case") else "false",
                        cstr(entry["unknown_keyword"]) if entry.get("unknown_keyword") else "nullptr", refusal,
                        "true" if entry.get("twice", True) else "false", required,
                        ",\n                                 ".join(cases)))
    out = ["", "// ---- the function cases (capi/tests/function_conformance.json, inline) ----", "",
           "/// One array of a function case: its key, MOJOLEARN_DTYPE_* word, rows, columns (0: a vector), elements (a",
           "/// complex array's (re, im) parts; a TEXT array's NUL-ended values) and its extents (empty: rows x cols).",
           "struct FunctionArray {", "    const char *key;", "    std::int64_t dtype;", "    std::int64_t rows;",
           "    std::int64_t cols;", "    const void *data;", "    std::vector<std::int64_t> shape;", "};", "",
           "/// An expected output by name: its values (a complex field's (re, im) parts) and tolerance (0: the same bits);",
           "/// a TEXT field's exact text (compared up to its first NUL), the field's dtype (-1: not checked) and its",
           "/// extents (when has_shape).",
           "struct FunctionExpect {", "    const char *name;", "    const double *values;", "    std::int64_t count;",
           "    double tolerance;", "    const char *text;", "    std::int64_t dtype;", "    bool has_shape;",
           "    std::vector<std::int64_t> shape;", "};", "",
           "struct FunctionCase {", "    const char *source;", "    mojolearn::Keywords values;",
           "    std::vector<FunctionArray> arrays;", "    std::vector<FunctionExpect> expect;",
           "    const char *refusal;  // the exact refusal text; nullptr: the call succeeds", "};", "",
           "struct FunctionEntry {", "    const char *function;  // the public path",
           "    const char *skip;      // why the C++ runner does not call it (c_pending, not offered); nullptr: replayed",
           "    bool owes_case;", "    const char *unknown_keyword;", "    bool has_refusal;",
           "    const char *refusal_param;", "    mojolearn::Value refusal_value;", "    const char *refusal_text;",
           "    bool twice;", "    std::int64_t required_arrays;  // the manifest's non-optional arrays",
           "    std::vector<FunctionCase> cases;", "};", ""]
    out += helpers
    out += ["", "inline std::vector<FunctionEntry> function_entries() {", "    std::vector<FunctionEntry> out;",
            "    out.reserve(%d);" % sum(1 for x in rows if not x.lstrip().startswith("//"))]
    out += rows
    out += ["    return out;", "}"]
    return out


def case_line(name, c, fixture_index, construct, refusal, fit_y, methods, pending_methods, attrs, pending_attrs,
              fit_form, fit, fit_keywords=()):
    """One conformance Case row (W2-GEN T-CR: a raise here skips the case with its reason, in the caller)."""
    return (
        "    out.push_back(Case{%s, &fixtures[%d], mojolearn::Keywords{%s},\n"
        "                       %s,\n"
        "                       %s, %s, %s, %s, %s,\n"
        "                       %s, %s,\n"
        "                       %s, %s, %s,\n"
        "                       %s, %s, %s, %s, %s,\n"
        "                       mojolearn::Keywords{%s}});" % (
            cstr(name), fixture_index[c.get("fixture", "shared")], ", ".join(construct), refusal,
            cstr(str(c.get("unknown_keyword", ""))), "true" if c.get("labels") else "false",
            cint(c.get("targets", 0)),
            "true" if c.get("digest") else "false", fit_y,
            served_word(methods, pending_methods, "score"), served_word(attrs, pending_attrs, "intercept_"),
            "true" if c.get("device") else "false", column_case(c.get("device"), "on_cpu"),
            column_case(c.get("device"), "on_gpu"),
            "true" if c.get("mode") else "false", column_case(c.get("mode"), "on_fast"), fit_form,
            "true" if c.get("gpu_only") else "false",
            # a fit of X of rank 3 (a recurrent net): the fixture's rows x cols as n x cols x 1, as capi_smoke.c
            "true" if len(shape_dims((input_of(fit, "X") or {}).get("shape"))) == 3 else "false",
            ", ".join(fit_keywords)))


def conformance_hpp(conformance, plans, function_conformance=None, left_classes=(), left_functions=()):
    plans = _plans_of(plans)
    estimators, _ = cpp_offered(plans)
    by_name = {e["name"]: e for e in estimators}
    all_by_name = {e["name"]: e for e in plans["estimators"]}
    reasons = {e["name"]: e["reason"] for e in plans["estimators"]}
    fixtures = conformance.get("fixtures", {"shared": conformance.get("fixture", {})})
    fixture_index = {}
    out = ["// SPDX-License-Identifier: Apache-2.0",
           "// GENERATED by tools/ops/gen_adapters.py --lang cpp from capi/tests/conformance.json and "
           "capi/mojolearn_api.json; do not edit.",
           "// The language-neutral conformance cases as C++ data; cpp/tests/conformance.cpp replays them. A case's "
           "fixture is",
           "// fixtures[k] (the JSON's \"fixtures\"); its construct values are passed to every construction of the "
           "case.", "#ifndef MOJOLEARN_CPP_CONFORMANCE_GENERATED_HPP", "#define MOJOLEARN_CPP_CONFORMANCE_GENERATED_HPP",
           "", "#include <array>", "#include <cstdint>", "#include <limits>", "#include <vector>", "",
           '#include "mojolearn/mojolearn.hpp"',
           # (lane adapter-split-key: split_cases names the generated classes)
           '#include "mojolearn/estimators.hpp"',
           "", "namespace conformance {", "",
           "inline constexpr std::int64_t schema_hash = %s;" % cint(conformance["schema_hash"]), "",
           "struct Fixture {", "    const char *name;", "    std::int64_t rows;", "    std::int64_t cols;",
           "    const double *x;", "    const double *y;", "    std::int64_t n_y;", "    const std::int32_t *y_codes;",
           "    std::int64_t n_codes;", "};", ""]
    rows = []
    for name, fx in fixtures.items():
        # W2-GEN T-CR: a fixture the C++ Fixture cannot hold (records with no numeric x, series_times' datetimes, no
        # rows / cols) is LEFT with its reason; the cases naming it are skipped (never a raise)
        k = len(rows)
        refs, mine = {}, []
        try:
            for key, values, element, show in (("x", fx.get("x", []), "double", lambda x: cdouble(x, "fixture x")),
                                               ("y", fx.get("y", []), "double", lambda x: cdouble(x, "fixture y")),
                                               ("y_codes", fx.get("y_codes", []), "std::int32_t",
                                                lambda x: str(int(x)))):
                if values:
                    array = "fixture_%d_%s" % (k, key)
                    mine.append("inline constexpr %s %s[] = {%s};" % (element, array,
                                                                      ", ".join(show(x) for x in values)))
                    refs[key] = (array, len(values))
                else:
                    refs[key] = ("nullptr", 0)
            row = "    Fixture{%s, %d, %d, %s, %s, %d, %s, %d}" % (
                cstr(name), int(fx["rows"]), int(fx["cols"]), refs["x"][0], refs["y"][0], refs["y"][1],
                refs["y_codes"][0], refs["y_codes"][1])
        except (Refused, KeyError, TypeError, ValueError, AttributeError) as why:
            out.append("// LEFT: fixture %s: the C++ Fixture cannot hold it (%s)" % (comment(name), comment(why)))
            continue
        out += mine
        fixture_index[name] = k
        rows.append(row)
    out.append("")
    out.append("inline constexpr std::array<Fixture, %d> fixtures = {{" % len(rows))
    out.append(",\n".join(rows))
    out.append("}};")
    skipped, cases = [], []
    for c in conformance["estimators"]:
        name = c["name"]
        if c.get("skip") in WHOLE_SKIPS:
            skipped.append((name, c["skip"]))
            continue
        if name not in by_name:
            skipped.append((name, reasons.get(name) or "not offered"))
            continue
        e = by_name[name]
        fit = next((m for m, form in e["cpp_methods"] if m["name"] == "fit" and form == "fit"), None)
        if fit is None:
            skipped.append((name, "C++ offers no fit form for it"))
            continue
        if name in left_classes or (name, "fit") in left_classes:
            skipped.append((name, "LEFT: estimators.hpp has no C++ class or fit for it (its LEFT line)"))
            continue
        y = input_of(fit, "y")
        fit_y = "FitY::none" if y is None else ("FitY::labels" if y.get("class_codes") else "FitY::targets")
        # lane FIX-TEMPLATES: a construct value C++ cannot pass skips the case with its reason; a refusal value it
        # cannot pass leaves the case without it (has_refusal false) with a LEFT line; never a raise
        construct = []
        try:
            for item in c.get("construct", []):
                if item["kind"] not in CONSTRUCT_KINDS:
                    raise Refused("cpp_template: conformance %s construct %s has kind %r" % (name, item["param"],
                                                                                            item["kind"]))
                construct.append("{%s, %s}" % (cstr(item["param"]), value_expr(
                    item["kind"], item.get("value"), item.get("cols"), "%s construct %s" % (name, item["param"]))))
            if c.get("fixture", "shared") not in fixture_index:
                raise Refused("cpp_template: conformance %s names fixture %s, which the JSON does not hold"
                              % (name, c.get("fixture")))
        except Refused as why:
            skipped.append((name, "LEFT: %s" % why))
            continue
        r = c.get("refusal")
        refusal = "false, nullptr, mojolearn::Value(), nullptr, nullptr"
        if r is not None:
            try:
                refusal = "true, %s, %s, %s, %s" % (cstr(r["param"]), value_expr(r["kind"], r.get("value"), None,
                                                                                 "%s refusal" % name),
                                                    cstr(r.get("stage", "")), cstr(r["text"]))
            except Refused as why:
                cases.append("    // LEFT: %s: its refusal case: %s" % (name, comment(why)))
        full = all_by_name[name]
        methods = {m["name"] for m in full["methods"]}
        pending_methods = {m["name"] for m in full["methods"] if m.get("c_pending")}
        attrs = {a["name"] for a in full["attributes"]}
        pending_attrs = {a["name"] for a in full["attributes"] if a.get("c_pending")}
        # lane A3-CPP (W1C-GEN RESULT 3 (6)): the fit's form (xy; y_only: no X; label_counts: X a column of ones) and a
        # GPU-only estimator (its fit refused on a CPU library, IVFIndex)
        # (a fit that takes no X, a forecaster's fit(y), is y_only whatever the JSON says: capi_smoke.c `case_fit_of`
        # reads the method's NO_X the same way)
        # W2-GEN T-CR: fit_form may be its number (0 xy, 1 y_only, 2 label_counts, 3 y_column, 4 y_pairs) or its word;
        # an X-less, y-less fit (inputs []) passes neither (FitForm::y_only with FitY::none)
        form_word = c.get("fit_form", "xy")
        form_word = {0: "xy", 1: "y_only", 2: "label_counts", 3: "y_column", 4: "y_pairs"}.get(form_word, form_word) \
            if isinstance(form_word, int) else form_word
        if input_of(fit, "X") is None and form_word not in ("y_column", "y_pairs"):
            form_word = "y_only"
        fit_form = {"xy": "FitForm::xy", "y_only": "FitForm::y_only", "label_counts": "FitForm::label_counts"}.get(
            form_word)
        if fit_form is None:
            # y_column / y_pairs: cpp/tests/conformance.cpp (not a file of this sub-lane) has no replay of them
            skipped.append((name, "LEFT: conformance fit_form %s has no replay in cpp/tests/conformance.cpp"
                            % form_word))
            continue
        if c.get("before_fit"):
            # an X-less PARTIAL_FIT before the fit: no C++ form passes it (mojolearn_member_call_named refuses
            # PARTIAL_FIT and the generic Estimator has no X-less partial fit), and a replay without it would fit
            # another model than the case states
            skipped.append((name, "LEFT: its before_fit (an X-less partial fit first), which the C++ Estimator cannot "
                            "call"))
            continue
        try:
            # lane AUDIT-W2-GEN: the case's fit_keywords, passed on EVERY fit of the case (capi_smoke.c's FK values)
            fit_keywords = []
            for item in c.get("fit_keywords", []):
                if item["kind"] not in CONSTRUCT_KINDS:
                    raise Refused("cpp_template: conformance %s fit keyword %s has kind %r" % (
                        name, item["param"], item["kind"]))
                fit_keywords.append("{%s, %s}" % (cstr(item["param"]), value_expr(
                    item["kind"], item.get("value"), item.get("cols"), "%s fit keyword %s" % (name, item["param"]))))
            case_row = case_line(name, c, fixture_index, construct, refusal, fit_y, methods, pending_methods, attrs,
                                 pending_attrs, fit_form, fit, fit_keywords)
        except (Refused, KeyError, TypeError, ValueError) as why:
            skipped.append((name, "LEFT: the C++ case form: %s" % comment(why)))
            continue
        cases.append(case_row)
    out += ["", "enum class FitY { none, targets, labels };", "enum class Served { served, absent, pending };",
            "/// The fit's form (capi/tests/conformance.json \"fit_form\"): X and y; y only (no X: a label transformer);",
            "/// the label counts of a column of ones as X (MultiLabelBinarizer's form).",
            "enum class FitForm { xy, y_only, label_counts };", "",
            "/// A device or mode case: the parameter, its stage, the value given and the refusal text expected.",
            "struct ColumnCase {", "    const char *param;", "    const char *stage;", "    const char *value;",
            "    const char *text;", "};", "",
            "struct Case {", "    const char *estimator;", "    const Fixture *fixture;",
            "    mojolearn::Keywords construct;", "    bool has_refusal;", "    const char *param;",
            "    mojolearn::Value value;", "    const char *stage;", "    const char *text;",
            "    const char *unknown_keyword;", "    bool labels;", "    std::int64_t targets;", "    bool digest;",
            "    FitY fit_y;", "    Served score;", "    Served intercept;", "    bool has_device;",
            "    ColumnCase device_on_cpu;", "    ColumnCase device_on_gpu;", "    bool has_mode;",
            "    ColumnCase mode_on_fast;", "    FitForm fit_form;",
            "    bool gpu_only;  // its fit is refused on a CPU library (needs a GPU)",
            "    bool x3;        // its fit takes X of rank 3: the fixture as n x cols x 1",
            "    mojolearn::Keywords fit_keywords;  // passed on every fit of the case (the JSON's \"fit_keywords\")",
            "};", "",
            "inline std::vector<Case> cases() {", "    std::vector<Case> out;",
            "    out.reserve(%d);" % sum(1 for x in cases if not x.lstrip().startswith("//"))]
    out += cases
    out += ["    return out;", "}", "",
            "/// An estimator with no case: `text` is the core's whole refusal of it by name where the manifest holds it",
            "/// (its \"c_pending\" words, core/member_host_door.mojo `member_host_named_refusal`), else nullptr.",
            "struct Skipped {", "    const char *estimator;", "    const char *reason;", "    bool refused_by_name;",
            "    const char *text;", "};", "",
            "inline constexpr std::array<Skipped, %d> skipped = {{" % len(skipped)]

    def pending_text(n, why):
        words = (all_by_name.get(n) or {}).get("c_pending") if why == "c_pending" else None
        return cstr(words) if words else "nullptr"

    out.append(",\n".join("    Skipped{%s, %s, %s, %s}" % (cstr(n), cstr(why), "true" if why in REFUSED_BY_NAME
                                                             else "false", pending_text(n, why))
                          for n, why in skipped))
    out.append("}};")
    method_rows, method_left = [], []
    for e in estimators:
        for m, form in ([] if e["name"] in left_classes else e["cpp_methods"]):
            if (e["name"], m["name"]) in left_classes:
                continue  # a method class_lines LEFT (lane FIX-TEMPLATES)
            if form == "names":
                continue  # W2-GEN T-CR: get_feature_names_out passes no detail::Method (call_names)
            try:
                words = method_literal(m, form).replace("detail::", "mojolearn::detail::")
            except (Refused, KeyError) as why:
                method_left.append("// LEFT: the method words of %s.%s: %s" % (e["name"], m["name"], comment(why)))
                continue
            method_rows.append("    MethodRow{%s, %s, %s}" % (cstr(e["name"]), cstr(m["name"]), words))
    out += [""] + method_left
    out += ["/// Every offered method with the words the generated class passes: the core must answer the same.",
            "struct MethodRow {", "    const char *estimator;", "    const char *method;",
            "    mojolearn::detail::Method words;", "};", "",
            "inline constexpr std::array<MethodRow, %d> methods = {{" % len(method_rows)]
    out.append(",\n".join(method_rows))
    out.append("}};")
    out += function_conformance_lines(function_conformance, plans, left_functions)
    out += split_case_lines(conformance, estimators, left_classes)
    out += ["", "} // namespace conformance", "", "#endif // MOJOLEARN_CPP_CONFORMANCE_GENERATED_HPP"]
    return "\n".join(out) + "\n"


def split_case_lines(conformance, estimators, left_classes=()):
    """Lane adapter-split-key: capi/tests/conformance.json "split_outputs" (split_by_attribute) as ONE generated
    function, `split_cases(report)`: each case fits its class on the rows x outputs y and calls the method's per-output
    form (`<method>_outputs`), reporting (what, passed) for the parts' count and each part's shape, and that a
    one-output fit gives one part, the whole answer. cpp/tests/conformance.cpp calls it."""
    by_name = {e["name"]: e for e in estimators}
    out = ["", "/// lane adapter-split-key: the per-output cut of a split method (split_by_attribute), replayed through the",
           "/// generated classes; report(what, passed) for each check.", "template <class Report>",
           "void split_cases(Report report) {"]
    for k, c in enumerate(conformance.get("split_outputs") or []):
        e = by_name.get(c["estimator"])
        split = None
        if e is not None and c["estimator"] not in left_classes:
            split = next((m for m, form in e["cpp_methods"] if m["name"] == c["method"] and form == "rows"
                          and cpp_split_offered(m) and (e["name"], m["name"]) not in left_classes), None)
        if split is None:
            out.append("    // LEFT: %s.%s: no C++ per-output form" % (comment(c["estimator"]), comment(c["method"])))
            continue
        cls = "mojolearn::" + cpp_name(e["name"], "estimator")
        nested = c.get("nested")
        if nested is not None and (nested["estimator"] not in by_name or nested["estimator"] in left_classes):
            out.append("    // LEFT: %s.%s: its nested base %s is not offered in C++" % (
                comment(c["estimator"]), comment(c["method"]), comment(nested["estimator"])))
            continue
        # lane fault-arms (2026-12-09): a META's case is made from its nested base (split_cases "nested"): the base
        # first, handed over as an estimator Value in the class's Params (the core clones it at construction)
        make = ["        %s m;" % cls]
        if nested is not None:
            make = ["        mojolearn::%s base;" % cpp_name(nested["estimator"], "estimator"),
                    "        %s::Params params;" % cls,
                    "        params.%s = mojolearn::Value(base);" % nested["param"],
                    "        %s m(params);" % cls]
        fn = cpp_name(split["public"] + "_outputs", "method")
        what = cstr("%s.%s" % (c["estimator"], c["method"]))
        rows, cols, t = int(c["rows"]), int(c["cols"]), int(c["outputs"])
        out += ["    {",
                "        static const double x%d[] = {%s};" % (k, ", ".join(cdouble(v, "split x") for v in c["x"])),
                "        static const double y%d[] = {%s};" % (k, ", ".join(cdouble(v, "split y") for v in c["y"])),
                "        static const double first%d[] = {%s};" % (k, ", ".join(
                    cdouble(c["y"][i * t], "split y") for i in range(rows))),
                "        const std::int64_t counts[] = {%s};" % ", ".join(cint(v) for v in c["counts"]),
                "        const mojolearn::Input X(x%d, %d, %d);" % (k, rows, cols)] + make + [
                "        m.fit(X, mojolearn::Input(y%d, %d, %d));" % (k, rows, t),
                "        const auto parts = m.%s(X);" % fn,
                # (the SPLIT rule: the one-array form refuses a fit of several outputs, naming this method)
                "        bool refused = false;",
                "        try {",
                "            (void)m.%s(X);" % cpp_name(split["public"], "method"),
                "        } catch (const mojolearn::Error &) {",
                "            refused = true;",
                "        }",
                "        report(%s, refused);" % what,
                "        report(%s, parts.size() == %d);" % (what, t),
                "        for (std::size_t j = 0; j < parts.size() && j < %d; ++j) {" % t,
                "            report(%s, parts[j].rows() == %d && parts[j].cols() == counts[j]);" % (what, rows),
                "        }"]
        if c.get("whole", True):
            out += ["        %s one;" % cls,
                    "        one.fit(X, mojolearn::Input(first%d, %d, 1));" % (k, rows),
                    "        const auto whole = one.%s(X);" % fn,
                    "        report(%s, whole.size() == 1 && whole[0].rows() == %d && whole[0].cols() == counts[0]);" % (
                        what, rows)]
        else:
            out += ["        (void)first%d;  // (a META fits a 2-D label matrix only: no one-output answer)" % k]
        out += ["    }"]
    out += ["    (void)report;", "}"]
    return out


# ---- render ----------------------------------------------------------------------------------------------------------

def identifiers(plans):
    """THE NAMES THIS TEMPLATE WRITES (lane adapter-names, for tools/ops/check_adapter_names.py): (scope, kind, core
    name, emitted) of every C++ identifier the headers take from a manifest name, through the same helpers (cpp_name,
    field_name, method_name, namespace_path) and offer filters (cpp_offered, function_reason) as `render`. Scopes are
    C++'s: "namespace:mojolearn[::<module path>]" (classes, functions, their params structs, constants, sub-namespaces),
    "class:<C>" (a class's methods, constructors and attribute accessors), "struct:<S>" (a params struct's fields),
    "fn:<owner>" (a function's or method's arguments). A name the template LEFTs (Refused) is not written, so not
    listed. A protocol method's C++ name (size, items, at, operator()) is the runtime's idiom, not a manifest name."""
    plans = _plans_of(plans)
    rows = []

    def add(scope, kind, core, make):
        try:
            rows.append((scope, kind, core, make()))
        except (Refused, KeyError):
            pass

    top = "namespace:mojolearn"
    estimators, _ = cpp_offered(plans)
    classes = [e for e in estimators if not e["constructs"]]
    class_of = {}
    for e in classes:
        try:
            class_of[e["name"]] = cpp_name(e["name"], "estimator")
        except Refused:
            continue
        rows.append((top, "estimator", e["name"], class_of[e["name"]]))
    for e in estimators:
        if e["constructs"] and e["constructs"][0] in class_of:
            method = e["constructs"][1]
            add("class:" + class_of[e["constructs"][0]], "method", method,
                lambda method=method: cpp_name(method, "constructor"))
    for e in classes:
        cls = class_of.get(e["name"])
        if cls is None:
            continue
        kwargs = bool(e.get("kwargs"))
        for p in e["params"]:
            add("struct:%s::Params" % cls, "field", p["name"], lambda p=p: field_name(p["name"], kwargs))
        for m, _form in e["cpp_methods"]:
            if m.get("protocol") is None:
                add("class:" + cls, "method", m["public"], lambda m=m: method_name(m))
            for kw in m["python_positional"]:
                add("fn:%s::%s" % (cls, m["public"]), "param", kw, lambda kw=kw: cpp_name(kw, "argument"))
        for a, _form, _element in e["cpp_attributes"]:
            add("class:" + cls, "attribute", a["name"], lambda a=a: cpp_name(a["name"], "attribute"))
    modules = [f["module"] for f in plans["functions"] if not function_reason(f)]
    modules += [c["module"] for c in plans["constants"]]
    for module in dict.fromkeys(m for m in modules if m):
        parts = module.split(".")
        for depth, part in enumerate(parts):
            try:
                parent = "::".join(["mojolearn"] + namespace_path(".".join(parts[:depth]), "module"))
            except Refused:
                break
            add("namespace:" + parent, "module", ".".join(parts[:depth + 1]),
                lambda part=part: cpp_name(part, "module part"))
    for f in plans["functions"]:
        if function_reason(f):
            continue
        try:
            scope = "namespace:" + "::".join(["mojolearn"] + namespace_path(f["module"], "function"))
            name = cpp_name(f["name"], "function")
        except Refused:
            continue
        rows.append((scope, "function", f["name"], name))
        # (lane adapters-thin: a tree_filled function's items array and structure param are no argument of their own)
        filled = f["tree_filled"]
        filled_arrays, filled_params = ({filled[2]}, {filled[1]}) if filled else (set(), set())
        values = [p for p in f["params"] if not p.get("dst_of") and p["name"] not in filled_params]
        if values:
            add(scope, "type", f["name"] + "_params", lambda: cpp_name(f["name"] + "_params", "function params struct"))
            struct = "struct:%s::%s_params" % (scope[len("namespace:"):], name)
            for p in values:
                add(struct, "field", p["name"], lambda p=p: field_name(p["name"]))
        owner = "fn:%s::%s" % (scope[len("namespace:"):], name)
        for a in f["arrays"]:
            if a["name"] not in filled_arrays:
                add(owner, "param", a["name"], lambda a=a: cpp_name(a["name"], "array"))
        for p in f["params"]:
            if p.get("dst_of"):
                add(owner, "param", p["name"], lambda p=p: cpp_name(p["name"], "out= parameter"))
    for c in plans["constants"]:
        try:
            scope = "namespace:" + "::".join(["mojolearn"] + namespace_path(c["module"] or "", "constant"))
        except Refused:
            continue
        add(scope, "constant", c["name"], lambda c=c: cpp_name(c["name"], "constant"))
    verify = plans.get("verify") or {}
    for struct, key in (("VerifyRow", "report"), ("VerifyCoverageRow", "coverage")):
        for name, _kind in verify.get(key) or []:
            add("struct:mojolearn::" + struct, "field", name, lambda name=name: cpp_name(name, "verify row field"))
    return rows


def render(manifest, conformance, function_conformance=None):
    # `function_conformance` (lane P3-W1B): capi/tests/function_conformance.json, handed over by gen_adapters.py; its
    # inline cases become conformance_generated.hpp's function_entries(), which cpp/tests/conformance.cpp replays.
    # One table of names per C++ scope, shared by the three headers (a function and a constant of one module meet in
    # one namespace); namespace mojolearn starts with the runtime's names
    top = {n: "the name %s, which the generated code uses" % n for n in SCOPE_RESERVED}
    top.update({n: "the runtime's %s" % n for n in RUNTIME_NAMES})
    scopes = {"mojolearn": top}
    # lane FIX-TEMPLATES: what the headers LEFT (a class, a (class, method), a function path) has no conformance row
    left_classes, left_functions = set(), set()
    # the manifest is read once (plan.build_plans); everything below renders plans
    plans = plan.build_plans(manifest, conformance, function_conformance)
    out = {OUT_ESTIMATORS: estimators_hpp(plans, top, left_classes)}
    out[OUT_FUNCTIONS] = functions_hpp(plans, top, scopes, left_functions)
    out[OUT_CONSTANTS] = constants_hpp(plans, top, scopes)
    out[OUT_CONFORMANCE] = conformance_hpp(plans["conformance"], plans, plans["function_conformance"], left_classes,
                                           left_functions)
    return out
