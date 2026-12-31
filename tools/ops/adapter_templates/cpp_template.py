# SPDX-License-Identifier: Apache-2.0
"""THE C++ TEMPLATE (tools/ops/gen_adapters.py --lang cpp; lane A-CPP, 2026-12-06).

Writes, from capi/mojolearn_api.json and the member conformance of capi/tests/conformance.cases:

    cpp/include/mojolearn/estimators.hpp     one class per offered estimator over the runtime's Model: its Params struct
                                             (one std::optional field per Python parameter, in the Python signature's
                                             order; a field left unset is not sent, so the core's default applies), its
                                             methods (fit, predict, transform, score, ...: the operation, inputs and
                                             output words from the manifest) and one accessor per fitted attribute
    cpp/include/mojolearn/functions.hpp      one inline function per public function in its module's namespace
                                             (mojolearn::metrics::r2_score), with a <name>_params struct
    cpp/include/mojolearn/constants.hpp      the public constants, typed, in their modules' namespaces
    cpp/tests/stub_forms_typed.cpp           THE FORMS TEST'S TYPED ENTRIES (OUT_FORMS): one generated function and
                                             one generated class per distinct signature shape over the stub library.
                                             (2026-12-14: the conformance runner's registry, registry_generated.hpp,
                                             went with cpp/tests/conformance.cpp.)

POSITIONAL ORDER (lane A2-CPP, from the manifest's per-method "positional", lane P3-W1B): a generated fit, partial_fit,
fit output or score takes its array arguments in Python's positional order (X, y, then the rest: KMeans.fit(X, y,
sample_weight)). A name the order holds that the method does not take as an input (Python's ignored y=None of a fit
without y) is an UNNAMED parameter with a default: accepted as Python accepts it, never passed. A rows method (predict,
transform, ...) takes X only (plus its Output overload): its optional y is Python's ignored y and a second Input
parameter would make `transform(X, out)` ambiguous with the Output form. Lane left-cpp (2026-12-10, `slots`): one argument per name in Python's
order (a keyword Python takes by position, a keyword input or a tuple argument's keywords a `const Value &`; a name
Python takes and never reads an unnamed Input), then the data inputs the order leaves out (Python's keyword-only X /
sample_weight) as optional Inputs.

NAMES THE RUNTIME MODEL HOLDS (audit left-cpp, MODEL_MEMBERS): the runtime Model's own C++ helpers take names no core
method, attribute or constructor takes (release, member_family, estimator_name, runtime_vendor, runtime_numeric_mode,
save_model, save_blob, ...), so the core's reset, save, load, family, estimator, vendor_used and numeric_mode_used are
generated under their own names and nothing is hidden. A generated member of a MODEL_MEMBERS name is never hidden and
never left out: generation FAILS (NameClash) naming both sides, and the runtime member is renamed. A method of the
name `std` or `mojolearn` is offered (a name before `::` is looked up among namespaces and types only). A method whose Python
name another method of the class holds as its core name (plan `public_taken`: Conv2d.forward_tensor, Python's forward on
a tensor id) is offered by its core name. Python's `key in obj` (protocol "contains") is `bool contains(key)`; a rows
output of a dtype no Matrix element holds (C64) is AnyArray in the core's dtype.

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
adapter-names, `cpp_name`): a dotted name's parts joined by "_" (LanguageModelTrainer.parameter_registry ->
LanguageModelTrainer_parameter_registry), any other non-identifier character "_", a digit first led by "n", a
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
without a model file has no mojolearn::load and no save_model(path)); the protocol "call" as operator(); a function
parameter's "dst_of" (out=: a `const Output *`), array lists ("list" / "named"); the top-level "package_version".
What C++ cannot express is LEFT with its reason (never a raise), except a core name that meets a runtime Model
member's name (NameClash, below): that FAILS generation, naming both sides.

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (plan.build_plans) and this
module reads only plans: the shared reason and method rule, call forms, positional order as stated, held / delivered
arrays, attribute answers, named constructors and fills are the plan's; C++'s own form rule (`method_form`) reads
method plans. The helpers a test hands a manifest (estimators_hpp, functions_hpp, method_form) plan it
first.
"""
import json
import math
import re

from adapter_templates import names as name_rule
from adapter_templates import plan
from adapter_templates import forms_expect
from adapter_templates import cross_language
from adapter_templates import views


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
OUT_SESSION = "cpp/include/mojolearn/session_functions.hpp"
OUT_CONSTANTS = "cpp/include/mojolearn/constants.hpp"
OUT_WORDS = "cpp/include/mojolearn/words.hpp"


def words_hpp(plans):
    """cpp/include/mojolearn/words.hpp: the manifest's words the runtime (mojolearn.hpp) reads, included by it before
    its first use: the vendor words (vendor_codes) and the operations that change no state (ops_keep_state). No
    include of mojolearn.hpp (it includes this file)."""
    stated = plans["words"]["stated"]
    vendors = sorted(stated["vendor_codes"].items(), key=lambda kv: kv[1])
    keep = sorted(stated["op_codes"][k] for k in stated["ops_keep_state"])
    out = ["// SPDX-License-Identifier: Apache-2.0", HEAD,
           "// The manifest's words the C++ runtime reads (tools/ops/adapter_templates/cpp_template.py `words_hpp`).",
           "#ifndef MOJOLEARN_CPP_WORDS_HPP", "#define MOJOLEARN_CPP_WORDS_HPP", "", "#include <cstdint>",
           "#include <string_view>", "",
           "namespace mojolearn {", "namespace generated {", "",
           "/// The word of a vendor code (the manifest's vendor_codes); \"unknown\" for a code it does not name.",
           "inline const char *vendor_word(std::int64_t code) noexcept {", "    switch (code) {"]
    out += ["        case %d: return %s;" % (code, cstr(word)) for word, code in vendors]
    out += ["        default: return \"unknown\";", "    }", "}", "",
            "/// The operations that change no state of the model they are called on (the manifest's ops_keep_state).",
            "inline bool op_keeps_state(std::int64_t op) noexcept {", "    switch (op) {"]
    out += ["        case %d:" % c for c in keep]
    out += ["            return true;", "        default:", "            return false;", "    }", "}", "",
            "/// A notice category's Python warning class (the manifest's notice_categories, read from the core's own",
            "/// lines); \"Warning\" for a code it does not name.",
            "inline const char *category_word(std::int64_t code) noexcept {", "    switch (code) {"]
    out += ["        case %d: return %s;" % (int(code), cstr(word))
            for word, code in sorted(stated["notice_categories"].items(), key=lambda kv: kv[1])]
    out += ["        default: return \"Warning\";", "    }", "}", "",
            "/// The identifier an error's class word alone says (the manifest's error_identifiers); \"INTERNAL\" for a word",
            "/// that says none.",
            "inline const char *error_word(std::string_view kind) noexcept {"]
    out += ["    if (kind == %s) return %s;" % (cstr(kind), cstr(name)) for kind, name in plan.error_kind_rows(stated)]
    out += ["    return \"INTERNAL\";", "}", "",
            "} // namespace generated", "} // namespace mojolearn", "", "#endif", ""]
    return "\n".join(out)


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
    "Estimator", "Column", "column", "AnyArray", "Outputs", "TextLabels", "LabelMatrix", "SavedModel", "detail", "generated",
    # lane A3-CPP (ABI 10): the sparse X, the model files
    "SparseMatrix", "load_bytes", "model_format",  # ("load" left: the generated code names only mojolearn::load<C>, qualified; CausalLM / SCVI / Sequential.load are offered)
    # lane w779: the points asked for, one array or its coordinates (objects.hpp)
    "Points",
    # lane forms-a: a function container output's item (contract K3 (c), kept this wave), the CSR record type
    "Item", "SparseResult",
    # lane w885: a function's answer in a Session, an array's place in such a call, and the modules' functions there
    # (lane w897: an estimator there)
    "SessionAnswer", "SessionArray", "SessionEstimator", "session_functions",
    # lane adapters-thin (THE CORE FORMS): the one nested reader's value; an answer read a window at a time
    "NestedValue", "Windows",
    # lane thin3-g1: one (train, test) split of a Windows walk
    "Split",
    # lane forms-c: THE TABLE X (mojolearn.hpp)
    "Table", "TableColumn"}
# The runtime Model's public and protected members: a generated method or accessor of the same name would hide them,
# so generation FAILS on one (NameClash). Audit left-cpp (2026-12-10, orchestrator's decision): the members whose names
# the core's own methods take were renamed in the runtime (reset -> release, family -> member_family, estimator ->
# estimator_name, numeric_mode_used -> runtime_numeric_mode, vendor_used -> runtime_vendor, save(path) -> save_model,
# save() -> save_blob); "load" left the list: the Model has no member load (mojolearn::load<C> is the namespace's)
MODEL_MEMBERS = {
    "valid", "handle", "member_family", "estimator_name", "release", "fitted_digest", "warnings", "classes_text",
    "attribute",
    # pass 3 wave 1 (W1C-GEN): the runtime methods the new C entries give (lane A3-CPP: now the runtime's)
    "training_digest", "runtime_numeric_mode", "runtime_vendor", "save_model", "clone", "attribute_shape", "result",
    "scalar_attribute", "integer_attribute", "number_or_none", "texts_attribute", "text_attribute", "list_attribute", "flag_attribute",
    "bytes_attribute", "save_blob", "restore", "create", "rebind", "grid_value", "fit_with", "fit_output", "call_rows",
    "call_into", "call_scalar", "call_labels", "Params", "Model",
    # lane adapters-thin (THE CORE FORMS): the container attribute's nested read, a keyed state attribute, the list form
    "nested_attribute", "keyed_states", "call_list",
    # lane w646 (method parity): a RESULT attribute's one read
    "attribute_result",
    # lane w660 (method parity): an ESTIMATOR attribute's one model, a list of byte strings
    "estimator_attribute", "byte_items_attribute",
    "read_param_times",
    # thin4-g1: the ragged X's call and the list form's in-place call
    "call_ragged", "list_into",
    # lane thin8-g1: the label sets' call (MultiLabelBinarizer's y as an array list)
    "call_label_sets",
    # lane A3-CPP (ABI 10): the runtime's new members, and each class's python_class
    "save_bytes", "set_params", "get_param", "shaped_attribute", "estimators_attribute", "call_result", "call_pair",
    "adopt", "python_class",
    # lane W2-GEN T-CR (ABI 11): the runtime's new members and each class's model-file words
    "call_names", "stored_attribute", "has_model_file", "file_format", "fit_output",
    # lane adapt2: the held arrays, the named-array delivery, the attribute answers
    "held", "held_", "held_block", "param_attribute", "optional_attribute",
    "call_admit", "call_sparse", "call_csr", "sparse_from", "result_rows", "refuse_csr",
    # adapters4: another model's held arrays (G4-2), a rows output in the core's dtype (G4-4)
    "held_of", "call_rows_any",
    # lane thin9-g1: the attribute setter over mojolearn_estimator_set_attribute (api-fix: 19 assignable attributes)
    "set_attribute",
    # lane adopt-go-cpp: the one C call, the core's whole answers (core-forms B1, B4), the B6 read and the blob's class
    "call_named", "invoke", "present", "get_params", "attribute_column_major", "state_class_of",
    # audit adopt-go-cpp: the kept presented forms (call_form's cache) and the members that ask them
    "call_form", "output_extent", "KeptForm", "forms_", "n_forms_", "form_next_",
    "own_changed", "with_extent"}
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


class NameClash(Exception):
    """A generated name meets the runtime Model's member of the same C++ name (MODEL_MEMBERS). Never a LEFT line and
    never C++ name hiding (audit left-cpp, 2026-12-10, the orchestrator's decision after Andrew's review): generation
    FAILS, naming both sides, and the fix is to rename the RUNTIME member (its helpers are C++-only, the core's names
    are the shared API). Not a Refused (nothing catches it: gen_adapters.py stops)."""


def claim(scope, names, name, what):
    """Records `name` in a scope's names; two things of one name in one scope are refused. A name the runtime Model's
    member holds (model_member_word) is a NameClash: generation fails."""
    if name in names:
        if names[name] == model_member_word(name):
            raise NameClash("cpp_template: %s %r in %s meets the runtime Model's member %s() of the same C++ name "
                            "(cpp/include/mojolearn/mojolearn.hpp): rename the runtime member (and MODEL_MEMBERS), "
                            "never hide it or leave the core's name out" % (what, name, scope, name))
        raise Refused("cpp_template: %s %r meets %s of the same C++ name in %s" % (what, name, names[name], scope))
    names[name] = what


#: names held in a class scope only so that the declarations after them still name the namespace: a member FUNCTION of
#: such a name is harmless (a name before `::` is looked up among namespaces and types only), so Session.std is offered
#: (lane left-cpp)
NAMESPACE_ONLY = {"std", "mojolearn"}


def member_claim(scope, names, name, what):
    """`claim` for a generated member FUNCTION: a name of NAMESPACE_ONLY is taken (lane left-cpp); a runtime Model
    member's name fails generation (claim's NameClash); any other meeting is refused as `claim` refuses it."""
    if name in NAMESPACE_ONLY and names.get(name) == reserved_word(name):
        names[name] = what
        return
    claim(scope, names, name, what)


def model_member_word(name):
    """What a class scope's names table holds for the runtime Model's member `name` (class_lines)."""
    return "the runtime Model's member %s" % name


def reserved_word(name):
    """What a scope's names table holds for a name the generated code uses (scope_names, class_lines)."""
    return "the name %s, which the generated code uses" % name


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
               "complex": "complex number (an array of one row: the real part, the imaginary part)",
               "estimator": "estimator", "estimator_list": "list of estimators"}
# Each reading's C++ field type: a param_grid is a Grid (applied by mojolearn_estimator_grid after construction); every
# other value, a nested estimator included, is a Value (the core reads the reading)
READINGS = {"estimator", "estimator_list", "param_grid", "scorer", "cv", "program",
            # lane adapt2: C52's session tensor id (an int, or Value::tensors for a list), a hook's handle, nn3's named
            # arrays (the construction's named-array overload) and nn2b2's held arrays (a std::vector<Input> field)
            "tensor", "hook", "named_arrays", "held_arrays"}


#: (2026-12-17) a list by its items (plan.list_items) and the Value that gives it (was "list of numbers" for every
#: list: a tokenizer's texts or decode_batch's id lists were documented as numbers)
LIST_WORDS = {"number": "list of numbers (Value::numbers; a whole-number list takes each whole double as that integer)",
              "text": "list of texts (Value::texts)",
              "integer_lists": "list of lists of whole numbers (Value::list of Value::list of int leaves: one TREE)",
              "any": "list (any Value: Value::list, Value::tuple, Value::integers, ...)"}


def value_doc(p):
    parts = str(p["value"]).split("|")
    unknown = [x for x in parts if x not in VALUE_WORDS]
    if unknown:
        raise Refused("cpp_template: parameter %s has value type %s: no C++ form for %s"
                      % (p["name"], p["value"], ", ".join(unknown)))
    items = plan.list_items(p)
    return " or ".join(LIST_WORDS[items] if x == "list" and items else VALUE_WORDS[x] for x in parts)


def reading(p):
    r = p.get("reading")
    if r is not None and r not in READINGS:
        raise Refused("cpp_template: parameter %s has reading %r, which the C++ template does not know"
                      % (p["name"], r))
    return r


def default_doc(p):
    if p.get("required"):
        return "required"
    if plan.own_language(p, LANG):
        return "default %s" % cstr(plan.own_language(p, LANG))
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
        # lane thin6-g1 (decided item 7): ONE line per typed field, its doc on the same line (`///<`, the member's
        # doc), and pack() one call over the field table (detail::pack_fields; was one `if` line per field)
        own = plan.own_language(p, LANG)
        out.append("%s    std::optional<Value> %s%s;  ///< %s" % (indent, field, " = Value(%s)" % cstr(own) if own else "",
                                                                    comment(doc)))
        # (lane adapters-thin, row 9: a lending pack lends EVERY ARRAY; the "lent" key is the core's, no flag here)
        packs.append("{%s, &%s::%s}" % (cstr(p["name"]), struct, field))
    if kwargs:
        claim("%s::%s" % (scope, struct), names, "kwargs", "the pass-through keywords (\"kwargs\": true)")
        out.append("%s    Keywords kwargs;  ///< Any other keyword by its name (Python's **kwargs: alias names pass "
                   "through to the core, which refuses an unknown one in its words)." % indent)
    # (lane g1-size2: its doc on its own line, `///<`: one line, the same doxygen)
    # lane w885: the one field table read as a call's packed values (the default) or as Keywords, what a session's call of
    # the function, or (lane w897) an estimator made in a session, sends (session_functions.hpp)
    out.append("%s    template <class R = detail::Pack> R pack() const { return detail::pack_fields<%s>(*this, %s, {%s}, %s, "
               "static_cast<R *>(nullptr)); }  ///< The set fields as the core's named values (borrowed from this struct: "
               "keep it alive for the call)%s." % (
                   indent, struct, "true" if lend else "false", ", ".join(packs), "&kwargs" if kwargs else "nullptr",
                   "; every ARRAY value is LENT (the core decides view or copy): the model holds its buffer, shared"
                   if lend else ""))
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
# an output dtype as the core's MOJOLEARN_DTYPE_* word (a two-output method's arrays)
DTYPE_WORDS = {"F32": "MOJOLEARN_DTYPE_F32", "F64": "MOJOLEARN_DTYPE_F64", "I32": "MOJOLEARN_DTYPE_I32",
               "I64": "MOJOLEARN_DTYPE_I64"}
# the C++ protocol of a Python dunder method (the manifest's "protocol", lane N-SPLIT R2-4; W1C-GEN RESULT 3 (5))
PROTOCOL_NAMES = {"len": "size", "iter": "items", "getitem": "at", "call": "operator()",
                  # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit): a named method, its two
                  # keywords by name (C++ has no assignment through operator[] without a proxy object)
                  "setitem": "set_item",
                  # lane left-cpp (2026-12-10): Python's `key in obj` (Checkpoint, SafetensorsFile, HFConfig): C++'s
                  # contains(key) (std::map::contains), a bool; before, the method was left out
                  "contains": "contains"}
# lane thin8-g1 (core8 / capi-root2 FOR THE LANGUAGE LANES): an estimator's check(X, *, method=None) is ITS OWN admit
# method now (CausalLM / the retired layer-placed causal LM class / Sequential: mojolearn_member_call_named routes it to the core check of the
# state, `_causal_check_call`), so C++ offers it on the class; the top-level check(estimator, X) function stays
CPP_RULES = dict(plan.OFFER_RULES, check_is_function=False)


def cpp_method_reason(m):
    """Why C++ does not offer method `m` at all (offer.py's rule, less what the C++ runtime now passes: lane A3-CPP),
    or None. The C++ runtime takes several and data-sized outputs (a RESULT read by name: Outputs), methods without X
    (mojolearn_member_call_named with x NULL), an X of rank 3 (MOJOLEARN_X_STEPS) and a partial fit's `classes`;
    `method_form` then picks the form or leaves the method out with its reason."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    if m["call_form"] == "admit":
        return plan.method_left_reason(m, CPP_RULES)  # lane wire-gen (C59): Model::call_admit
    if any(i.get("scalar") for i in m["inputs"]):
        return "takes a scalar argument (%s): its C encoding is open (spec C23, Q4)" % ", ".join(
            i["name"] for i in m["inputs"] if i.get("scalar"))
    other = [i["name"] for i in m["inputs"] if i["name"] not in CPP_INPUTS]
    if other:
        return "takes %s: the C++ runtime has no form for it in this pass" % ", ".join(other)
    x = input_of(m, "X")
    # (lane w620c, a parity defect: a rank-1 X, ProphetForecaster's fit(t [o]) / predict(t [m]), was refused "the C++
    # runtime passes a matrix or an n x t x f array", while Go, Rust, Python, Julia, R and Lean pass it: an Input of rank
    # 1, Input(data, {n}), which the runtime describes as the vector it is)
    if x is not None and len(shape_dims(x.get("shape"))) not in (1, 2, 3):
        return "takes X of shape %s: the C++ runtime passes a vector, a matrix or an n x t x f array" % x.get("shape")
    return None


def cpp_estimator_reason(e):
    """offer.py's estimator rule, except that an estimator left out only for its FIT (no X, several outputs, a rank-3 X)
    is offered when C++ has a form for that fit (lane A3-CPP)."""
    base = e["reason"]
    if base is None or e["c_pending"] or not e[
            "routed"]:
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
        # (an output with a "when", kneighbors' distances under return_distance=False, exists for some calls only: the
        # call keeps a RESULT, which holds only the outputs the call has, the absent one marked by the core in
        # "@present", read as a function's is; two caller dsts would have the core write both. It is sized by the core
        # with its keywords too, so n_neighbors= no longer has to match the constructor's)
        # (the plan gives every output a "when" key, True or False: plan.py; testing the key's presence made EVERY
        # two-output method lose its direct write, which tools/tests/test_gen_template_cpp.py caught)
        conditional = any(isinstance(o, dict) and o.get("when") for o in (m.get("outputs") or []))
        if form == "rows" and op != "FIT" and x is not None and len(m.get("outputs") or []) == 2 \
                and pair_shape(m) is not None and input_of(m, "sample_weight") is None and not conditional:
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
            # lane w646b (method parity; was LEFT "takes sample_weight for a rows output (mojolearn_member_call reads
            # weights for SCORE only)", AdaBoost's staged_score): the call that carries the weights is
            # mojolearn_member_call_named, which Go's callSelf, Mojo's call_sized and this runtime's call_result make:
            # the "result" form (Model::call_result, X, y and sample_weight as given, every output by name). Only
            # methods that were LEFT reach here (a weighted rows method had no form before)
            return "result", None
        # rows and columns (a query method's too: the query flags go with the ask) are the core's answer for each call
        # (mojolearn_member_outputs); a size the inputs do not give is refused there in words. A required y (a
        # transform's: RegressOut's covariates, a label transformer's labels) travels with the call (ABI 10)
        return "rows", None
    if form == "scalar":
        return "scalar", None
    if form == "self" and not m.get("result_object"):
        # lane w620c (a parity defect: every method of another operation that returns the model, Python's `return
        # self`, was left out of C++ (141 header lines: TfidfTransformer / FeatureHasher / DictVectorizer.fit, the
        # set_* and *_ methods ...) while Python serves it through call_named): the ONE call_result
        # (mojolearn_member_call_named with n_dst 0, the RESULT read by no one), then the model, as `fit` returns it
        return "self_call", None
    return None, "C++ runtime: output form %s of operation %s has no C++ form in this pass" % (form, op)


#: the MOJOLEARN_INPUT_* bits of capi/mojolearn_core.h by value (gen_member_schema.py INPUT_BITS), in bit order: the
#: names a method's inputs word is written in
INPUT_BIT_NAMES = ((1, "MOJOLEARN_INPUT_X"), (2, "MOJOLEARN_INPUT_Y"), (4, "MOJOLEARN_INPUT_Y_CODES"),
                   (8, "MOJOLEARN_INPUT_WEIGHTS"), (16, "MOJOLEARN_INPUT_Y_LABELS"), (32, "MOJOLEARN_INPUT_CLASSES"),
                   (64, "MOJOLEARN_INPUT_EXOG"), (128, "MOJOLEARN_INPUT_LENGTHS"), (256, "MOJOLEARN_INPUT_NO_X"),
                   (512, "MOJOLEARN_INPUT_X3"), (1024, "MOJOLEARN_INPUT_SCALARS"), (2048, "MOJOLEARN_INPUT_Y_OPTIONAL"),
                   (4096, "MOJOLEARN_INPUT_SPARSE"), (8192, "MOJOLEARN_INPUT_Y_RAW"), (16384, "MOJOLEARN_INPUT_X4"),
                   (32768, "MOJOLEARN_INPUT_Y_VECTOR"),
                   # audit core-forms (T1): the row-independence bit the core ors into a method's word
                   (65536, "MOJOLEARN_INPUT_ROWS_INDEPENDENT"),
                   (131072, "MOJOLEARN_INPUT_Y_SERIES"),
                   # lane w937a: a call of the method changes its estimator (the schema's "changes_state")
                   (262144, "MOJOLEARN_INPUT_CHANGES_STATE"))


def inputs_mask(m):
    """The method's MOJOLEARN_INPUT_* mask as the core answers it: the manifest's `inputs_word`, the very word the
    core's table is written from (tools/ops/gen_member_schema.py `method_words` plus the sparse bit), written as the
    header's names. Lane r8-cpp-rust: this template rebuilt the mask from the inputs by a second rule, which missed
    MOJOLEARN_INPUT_Y_VECTOR (32768) and MOJOLEARN_INPUT_SPARSE (4096): round 8's 395 "generated words are not the
    core's" lines (and, before it, lane A3-CPP's missing Y_OPTIONAL). Deleted: that rule and the plan's `core_inputs`
    it read for a label-set method; the manifest's word is the method's, whatever the plan does with its inputs."""
    word = m.get("inputs_word")
    if not isinstance(word, int) or isinstance(word, bool) or word < 0:
        raise Refused("cpp_template: method %s has no inputs_word (the core's MOJOLEARN_INPUT_* mask): rerun "
                      "tools/ops/gen_member_schema.py" % m.get("name"))
    bits = [name for bit, name in INPUT_BIT_NAMES if word & bit]
    rest = word & ~sum(bit for bit, _ in INPUT_BIT_NAMES)
    if rest:
        raise Refused("cpp_template: method %s's inputs word %d holds bits %d no MOJOLEARN_INPUT_* name says"
                      % (m.get("name"), word, rest))
    return " | ".join(bits) if bits else "0"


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


def matrix_element(e, m):
    """True when a rows output has a Matrix element type (`element_of`); False when its dtype has none (C64, C128, U8,
    ...: the method answers AnyArray in the core's dtype, lane left-cpp)."""
    return (m["output"].get("role") == "class_codes" and fit_takes_labels(e)) or m["output"].get("dtype") in ELEMENT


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
    # lane left-cpp (2026-12-10): a data input the order leaves out is KEYWORD-ONLY in Python (the meta-learners'
    # fit(Y, T, *, X=None, sample_weight=None), python_template.py `late_inputs`): C++, which has no keyword-only
    # arguments, takes it after the order as an optional Input, in X, y, sample_weight order. Before, the whole method was
    # left out (DRLearner / SLearner / TLearner / XLearner had no fit)
    return order + [n for n in INPUT_ORDER if n not in order and input_of(m, n) is not None]


def slots(m):
    """THE C++ ARGUMENT SLOTS of a method in Python's order (lane left-cpp, 2026-12-10): [(kind, name)] with kind
    "input" (X, y or sample_weight, an Input), "ignored" (a name Python takes and never reads: an unnamed Input with a
    default, never passed; plan `unused`), "value" (a keyword Python takes by position, a keyword input or an item
    of a tuple argument: a `const Value &` sent by its name), or "array" (a DECLARED ARRAY Python takes by position:
    a `const Input &` sent in the call's array block by its name, `array_prelude`). One slot per name: a name of the positional order that
    python_positional repeats is not written twice (before, ARIMA.forecast took exog twice and sent it twice, and the
    Theta family's fit took a `Value y_` beside its Input y). Python's ONE tuple argument holding several keywords
    (manifest "python_tuple_keyword": the recurrent step's state = (h_0, c_0)) is one Value per keyword, sent by its
    name (Python's adapter splits it the same way). A declared array or keyword the order holds that Python does not
    take by position travels by name in `keywords`."""
    inputs = {i["name"] for i in m["inputs"]}
    tuple_kw = {p: list(ks) for p, ks in (m.get("python_tuple_keyword") or {}).items() if isinstance(ks, list)}
    unused = set(m.get("unused") or [])
    params = {q["name"] for q in m.get("params") or []}
    arrays = {a["name"] for a in m.get("arrays") or []}
    variadic = {a["name"] for a in m.get("arrays") or [] if a.get("variadic")}
    by_position = list(m["python_positional"])
    aliases = m.get("python_input_alias") or {}
    order = positional(m)
    out = []
    for name in order:
        if name in aliases:
            # (compile round 2026-12-10: Python's other name of an input, PLSRegression.fit's deprecated Y for y, is
            # skipped as plan.unused_names says every template but Python's does)
            continue
        if name in plan.KEYWORD_INPUTS and name in inputs:
            # lane A3-CPP (ABI 10): a partial fit's `classes` travels as its keyword; W2-GEN T-CR (ABI 11): exog and
            # lengths too (Value::array / Value::integers / Value::texts), borrowed for the call; None is not sent
            out.append(("value", name))
        elif name in tuple_kw:
            out += [("value", k) for k in tuple_kw[name]]
        elif name in INPUT_ORDER:
            # (an X / y / sample_weight the method does not take: Python's ignored y=None of a fit without y)
            out.append(("input" if name in inputs else "ignored", name))
        elif name in inputs:
            raise Refused("cpp_template: %s's positional argument %s is an input C++ does not pass" % (m["name"], name))
        elif name in unused:
            # (the forecasters' X_future: Python takes it and never reads it)
            out.append(("ignored", name))
        elif name in arrays and name not in params:
            # 2026-12-16: a DECLARED ARRAY Python takes by position (the recurrent fit / partial_fit's lengths, h_0, c_0;
            # SCVI's batch, labels) is an Input sent in the call's array block under its name (`array_prelude`), the
            # one form of every other adapter (Python's `_keyword_array_block`, Go's KeywordArrays, Rust's Options). Was a
            # `const Value &` sent as a keyword VALUE, which the core refuses as an unexpected keyword. A VARIADIC one
            # (validation_data's (X_val, y_val[, lengths_val])) is several entries: it travels in `keywords`
            # (Keywords::array once per item), as a declared array Python does not take by position
            if name not in variadic:
                out.append(("array", name))
        elif name in by_position:
            # (a keyword or keyword array Python takes by position: in its place, sent by name)
            out.append(("value", name))
        elif name in arrays or name in params:
            # adapters5 (genfix4 G4-4: Sequential.predict / predict_proba, X then lengths, dtype, graph): a declared
            # array or keyword of the positional order travels by name in `keywords` (as Rust's Options and Go's
            # CallOption carry it)
            continue
        else:
            raise Refused("cpp_template: %s's positional argument %s has no C++ form" % (m["name"], name))
    written = {n for _kind, n in out} | set(order)
    for kw in by_position:
        # W2-GEN T-CR: the keywords Python takes BY POSITION after the inputs (offer.positional_keywords: MCMC's run)
        if kw in written or kw in inputs or kw in INPUT_ORDER or kw in unused:
            continue
        out += ([("value", k) for k in tuple_kw[kw]] if kw in tuple_kw
                else ([("array", kw)] if kw not in variadic else []) if kw in arrays and kw not in params
                else [("value", kw)])
        written.add(kw)
    return out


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
    # the argument rule (function_lines; lane adapter-fix): a Value argument's name escaped, never refused, past the
    # other arguments, X / y / sample_weight and the names the signature and body use (SCOPE_RESERVED)
    taken = {"keywords", "keywords_given", "out"} | set(INPUT_ORDER) | SCOPE_RESERVED
    block = []
    # (lane left-cpp: one pass over `slots`, Python's order with one slot per name; a Value keeps Python's default,
    # None: not sent, the core's default applies, and a required one left unset is refused by the core in its words)
    for kind, name in slots(m):
        if kind == "value":
            arg = free_argument(cpp_name(name, "argument"), taken)
            taken.add(arg)
            params.append("const Value &%s = Value()" % arg)
            extra.append((name, arg))
            optional_seen = True
            continue
        if kind == "array":
            # 2026-12-16 (slots' "array"): an Input, absent by default, put in the call's array block by `array_prelude`
            arg = free_argument(cpp_name(name, "argument"), taken)
            taken.add(arg)
            params.append("const Input &%s = Input()" % arg)
            block.append((name, arg))
            optional_seen = True
            continue
        if kind == "ignored":
            params.append("const Input & /* %s: ignored, as Python ignores it */ = Input()" % name)
            optional_seen = True
            continue
        i = inputs[name]
        if i.get("optional") or optional_seen:
            params.append("const Input &%s = Input()" % name)
            optional_seen = True
        else:
            params.append("const Input &%s" % name)
        given[name] = name
    params.append("const Keywords &%s = Keywords()" % ("keywords_given" if block else "keywords"))
    args = [given.get(n, "Input()") for n in INPUT_ORDER]
    named = "{%s}" % ", ".join("{%s, &%s}" % (cstr(k), a) for k, a in extra) if extra else ""
    return ", ".join(params), args, named, block


def array_prelude(block):
    """2026-12-16: the first lines of a method body whose signature takes declared arrays as Inputs (slots' "array"):
    the caller's keywords copied once into `keywords`, each present array added under its name (Keywords::array), so
    the body's one call sends them in the call's array block. Nothing for a method without such arrays. Once per call,
    over a few arguments."""
    if not block:
        return []
    lines = ["        Keywords keywords = keywords_given;"]
    for name, arg in block:
        lines.append("        if (%s.present()) keywords.array(%s, %s);" % (arg, cstr(name), arg))
    return lines


def with_prelude(lines, opening, block):
    """`lines` with `array_prelude(block)` after every line that ends with `opening` (a method's signature and its
    brace)."""
    prelude = array_prelude(block)
    if not prelude:
        return lines
    out = []
    for line in lines:
        out.append(line)
        if line.endswith(opening):
            out += prelude
    return out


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
    """(the `const Value &` parameters, the detail::Named list, the declared arrays [(name, argument)]) of a rows
    method's keyword arguments: its keyword inputs (offer.KEYWORD_INPUTS) in its order, then the keywords Python takes by
    position (offer.positional_keywords); a declared array Python takes by position is a `const Input &` (slots'
    "array", sent by `array_prelude`)."""
    params, extra, block = [], [], []
    taken = {"X", "y", "sample_weight", "out", "keywords", "keywords_given"} | SCOPE_RESERVED
    # (lane left-cpp: the Value slots of `slots`, one per name, in Python's order; before, a keyword input the
    # positional order and python_positional both hold was taken twice)
    for kind, name in slots(m):
        if kind not in ("value", "array"):
            continue
        # the argument rule (function_lines; lane adapter-fix): escaped, never refused
        arg = free_argument(cpp_name(name, "argument"), taken)
        taken.add(arg)
        if kind == "array":
            params.append("const Input &%s = Input()" % arg)
            block.append((name, arg))
            continue
        params.append("const Value &%s = Value()" % arg)
        extra.append((name, arg))
    named = "{%s}" % ", ".join("{%s, &%s}" % (cstr(k), a) for k, a in extra) if extra else ""
    return params, named, block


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
    if m["calls_functions"]:
        # lane w885: what every function and estimator of a session calls (session_functions.hpp): private. The arrays the
        # two nested values name are the call's array block, those given by position first
        kinds = ", ".join(cstr(o.get("kind")) for o in m.get("outputs") or [])
        return ["private:", "    friend class detail::SessionFunctions;",
                "    friend class ::mojolearn::SessionEstimator;",
                "    SessionAnswer %s(const char *path, const Value &positional, const Value &named) {" % name,
                "        static const detail::Method method_ = detail::method_of(python_class, %s);" % cstr(m["name"]),
                "        std::vector<Input> arrays_ = positional.tree_items();",
                "        arrays_.insert(arrays_.end(), named.tree_items().begin(), named.tree_items().end());",
                "        return SessionAnswer(call_admit(method_, arrays_, std::vector<std::string>(), {%s}," % kinds,
                "            Keywords{{\"function\", Value(std::string(path))}, {\"positional\", positional},",
                "                     {\"arguments\", named.after(positional.tree_items().size())}}));",
                "    }", "public:"]
    args, build, keys = [], [], "{}"
    taken = {"keywords", "arrays_", "keys_", "r_", "method_", "item"}
    # lane fix-cpp-args (2026-12-10): the named block's sources in the declared order ((form, argument, core name,
    # optional)): a caller-named list (a variadic array) or one array sent under its own core name
    named = []
    held_by = []  # adapters4 (genfix4 G4-2): (param, argument) of the models whose held arrays the block passes
    holds_arg = None  # lane w667: the argument whose arrays the call adds to the held ones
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
        if m.get("arrays_named") and a.get("variadic"):
            # (a caller-named list: a state_dict's entries, or a dict param's array entries, "dict_of")
            args.append("const std::vector<std::pair<std::string, Input>> &%s" % arg)
            named.append(("list", arg, a["name"], False))
        elif m.get("arrays_named"):
            # lane fix-cpp-args: a declared array of a named block (the conformal X_train / y_train, MoEBlock's router)
            # is ONE Input sent under its core name, as Python's block holds it (_dict_of_block: the declared arrays
            # under their names, then the dict params' entries). It was a list argument the body never read: only
            # the LAST array's list was sent (`named = arg` overwrote it), the caller's X_train / y_train dropped.
            args.append("const Input &%s%s" % (arg, " = Input()" if a.get("optional") else ""))
            named.append(("one", arg, a["name"], bool(a.get("optional"))))
        elif a.get("variadic"):
            args.append("const std::vector<Input> &%s" % arg)
            build.append(("list", arg))
            if a.get("holds"):
                holds_arg = arg  # lane w667 (plan "holds"): kept with the held arrays after the call
        else:
            # (a SPARSE array, offer.sparse_array: an Input of a SparseMatrix, its descriptor and LAYOUT_SPARSE word)
            args.append("const Input &%s%s" % (arg, " = Input()" if a.get("optional") else ""))
            build.append(("one", arg))
    if named:
        body = ["        std::vector<Input> arrays_;", "        std::vector<std::string> keys_;"]
        for k, (form, arg, core, optional) in enumerate(named):
            if form == "one":
                # (an optional one not given sends nothing: Python's block holds only what it was given)
                ind = "            " if optional else "        "
                if optional:
                    body.append("        if (%s.present()) {" % arg)
                body += [ind + "keys_.push_back(%s);" % cstr(core), ind + "arrays_.push_back(%s);" % arg]
                if optional:
                    body.append("        }")
                continue
            body.append("        for (const auto &item : %s) {" % arg)
            if k:
                # (a key the block already holds is one array, the first given: Python's _dict_of_block; a linear
                # look over the block's few keys, once per entry of the call)
                body.append("            if (std::find(keys_.begin(), keys_.end(), item.first) != keys_.end()) "
                            "continue;")
            body += ["            keys_.push_back(item.first);", "            arrays_.push_back(item.second);",
                     "        }"]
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
    if holds_arg and not (not outs or set(kinds) <= {"none", "self"}):
        raise Refused("cpp_template: %s: a method holding arrays (\"holds\") answers nothing" % m["name"])
    if not outs or set(kinds) <= {"none", "self"}:
        # (lane w667: the added arrays kept with the held ones once the core took them: call_admit throws first)
        keep = (["        held_.insert(held_.end(), %s.begin(), %s.end());" % (holds_arg, holds_arg)]
                if holds_arg else [])
        return doc + ["    %s &%s(%s) {" % (cls, name, sig)] + body + ["        %s;" % call] + keep + [
            "        return *this;", "    }"]
    if len(outs) == 1 and kinds[0] in ("tensor", "int"):
        return doc + ["    std::int64_t %s(%s) {" % (name, sig)] + body + ["        return %s.words[0];" % call, "    }"]
    if len(outs) == 1 and kinds[0] == "scalar":
        return doc + ["    double %s(%s) {" % (name, sig)] + body + ["        return %s.value;" % call, "    }"]
    if len(outs) == 1 and kinds[0] == "state":
        return doc + ["    mojolearn::Estimator %s(%s) {" % (name, sig)] + body + [
            "        AdmitResult r_ = %s;" % call, "        return mojolearn::Estimator(std::move(r_.states[0]));", "    }"]
    if len(outs) == 1 and kinds[0] == "data" and method_output_nested(outs[0]):
        # lane adapters-thin (THE CORE FORMS, plan output "nested"): a list output as the core nested it; lane thin6-g1
        # (thin5-core D3): a METHOD output's tuple / list too (Session.shape, learning_rates: the core's fields
        # "<output>.<i>" with the output a TUPLE / LIST in "@nesting"). Deleted: the std::vector wrap of the old plain
        # field (output_container_cpp, detail::output_items)
        return doc + ["    NestedValue %s(%s) {" % (name, sig)] + body + [
            "        return %s.outputs.take_nested(%s);" % (call, cstr(outs[0].get("name"))),
            "    }"]
    if kinds and set(kinds) <= {"tensors", "data"}:
        return doc + ["    Outputs %s(%s) {" % (name, sig)] + body + ["        return %s.outputs;" % call, "    }"]
    return doc + ["    AdmitResult %s(%s) {" % (name, sig)] + body + ["        return %s;" % call, "    }"]


def contains_lines(m, name, shown_name):
    """Lane left-cpp (2026-12-10): Python's `key in obj` (protocol "contains": Checkpoint, SafetensorsFile, HFConfig;
    an admit method of one text value and one int output) as C++'s `bool contains(key)`: the key one Value borrowed for
    the call (detail::Named, as at(ind) lends its index), the core's 0 / 1 as a bool. Nothing else is done here."""
    values = [q for q in m.get("params") or [] if not q.get("keyword_only")]
    outs = m.get("outputs") or []
    if len(values) != 1 or len(outs) != 1 or outs[0].get("kind") != "int" or m.get("arrays"):
        raise Refused("cpp_template: %s (protocol contains) is not one key and one int answer" % m["name"])
    key = values[0]["name"]
    arg = free_argument(cpp_name(key, "argument"), {"keywords", "key_", "method_"} | SCOPE_RESERVED)
    return ["    /// %s(%s): Python's `%s in obj` (__contains__): true when it holds it (the core answers, and refuses a "
            "bad key in Python's words)." % (shown_name, key, key),
            "    bool %s(std::string %s, const Keywords &keywords = Keywords()) {" % (name, arg),
            "        static const detail::Method method_ = detail::method_of(python_class, %s);" % cstr(m["name"]),
            "        const Value key_(std::move(%s));" % arg,
            "        return call_admit(method_, std::vector<Input>(), std::vector<std::string>(), {%s}, keywords, "
            "{{%s, &key_}}).words[0] != 0;" % (cstr("int"), cstr(key)),
            "    }"]


def method_forms_doc(m):
    """lane forms-a round 2 (lane wiring-core's method keys, read from the method plan): the doc lines of what the
    caller hands over; the runtime adds nothing (an Input of shape {n, c, h, w} already is n rows of c*h*w). First the
    method's own text (the schema's method "doc", 2026-12-16) and its outputs' texts (the schema's output "doc"; its
    keywords' are on the method's keyword line, `keyword_doc`)."""
    out = ["    /// %s" % comment(m["doc"])] if m.get("doc") else []
    arrays = [a for a in m.get("arrays") or [] if a.get("doc")]
    if arrays:
        out += ["    /// Arrays:"] + ["    /// - %s: %s" % (a["name"], comment(a["doc"])) for a in arrays]
    outs = [o for o in m.get("outputs") or [] if o.get("doc")]
    if outs:
        out += ["    /// Outputs:"] + ["    /// - %s: %s" % (o["name"], comment(o["doc"])) for o in outs]
    # (lane forms-c, plan.TABLE_FORM, method key x_table: the X of rows may be THE TABLE X; lane thin4-g1, D4: said once
    # in the class doc, class_lines, no longer on each method)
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
    if form != "rows":
        # 2026-12-16: a signature with declared arrays (slots' "array") opens its body with `array_prelude` (the rows
        # form writes its own, from value_args); only a line opening with that signature gets it
        try:
            params, _args, _named, block = signature(m)
        except (Refused, KeyError):
            params, block = "", []
        lines = with_prelude(lines, "(%s) {" % params, block)
    if m.get("protocol") is None and method_name(m) != m["public"]:
        lines = ["    /// %s" % name_rule.renamed_doc(m["public"], method_name(m))] + lines
    if m.get("public_taken"):
        # lane left-cpp (plan `public_taken`, cpp_offered): offered by its core name
        lines = ["    /// Python's %s for this form of its argument (Python picks it by the argument's type; %s() is the "
                 "other form): offered here by its core name." % (m.get("python_name"), m.get("python_name"))] + lines
    return lines


# (Deleted, lane mlb-fix: `label_sets`, this template's own reading of the manifest's "python_ragged" (5 lines). The
# plan says it: `label_sets` true and one variadic array "y", no inputs (plan.method_plan); `_method_lines` reads it.)


def label_sets_lines(cls, m, name, shown_name, form, lit):
    """A label-sets method (THE LABEL SETS, plan `label_sets`: MultiLabelBinarizer's fit / transform / fit_transform;
    core/member_call_forms.mojo `member_call_label_sets`): y one Input per sample (a std::vector of numbers or of std::string each,
    viewed / packed once by Input), ONE call (Model::call_label_sets: the entries named "y" in the array block, no X, no
    y); a plain fit returns the model, any other form every output by name. (Deleted, lane thin8-g1: the caller's
    flatten of the sets into one y and their counts X.)"""
    out = ["    /// %s(y): %s; y: the samples' label sets, one Input per sample (a std::vector of numbers or of "
           "std::string), sent as the call's array list (the core joins them)." % (
               shown_name, "fits the model in place and returns it" if form == "fit"
               else "answers every output by name (Outputs)")]
    out += keyword_doc(m)
    if form == "fit":
        out += ["    %s &%s(const std::vector<Input> &y, const Keywords &keywords = Keywords()) {" % (cls, name),
                "        call_label_sets(%s, y, keywords);" % lit,
                "        return *this;",
                "    }"]
    else:
        out += ["    Outputs %s(const std::vector<Input> &y, const Keywords &keywords = Keywords()) {" % name,
                "        return call_label_sets(%s, y, keywords);" % lit,
                "    }"]
    return out


def _method_lines(e, cls, m, form, names):
    name = method_name(m)
    # (Session.std: member_claim; a runtime Model member's name fails generation, NameClash)
    member_claim("class %s" % cls, names, name, "method %s" % m["name"])
    return _method_body(e, cls, m, form, names, name)


def _method_body(e, cls, m, form, names, name):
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
    if form == "admit" and m.get("protocol") == "contains":
        return contains_lines(m, name, shown_name)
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
    if m["label_sets"]:
        return label_sets_lines(cls, m, name, shown_name, form, lit)
    y = input_of(m, "y")
    labels_y = y is not None and y.get("class_codes")
    labels_doc = ("; y is the class labels, numbers (float, double, int32 or int64) or text (std::vector<std::string>, "
                  "TextLabels), encoded by the core")
    params, (X, yy, w), named, _block = signature(m)  # (the block's prelude: `method_lines`)
    extra = with_extra(named)
    # (lane left-cpp: the arguments as written, one per name: was the order and python_positional joined, run(rng_key,
    # rng_key))
    shown = ", ".join(n for _kind, n in slots(m)) if form != "rows" else "X"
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
        if form == "fit":
            # lane adopt-go-cpp (core-forms B2): the fit's ONE call answers the result object in its RESULT (call_result:
            # mojolearn_member_call_form's RESULT for a result-object fit), each field moved out by name; was the fit,
            # then one stored_attribute read per field
            attrs = m["result_object"]["attributes"]
            out.append("        Outputs answer = call_result(%s, %s, %s, %s, keywords%s);" % (lit, X, yy, w, extra))
            out.append("        return %s{%s};" % (struct, ", ".join("answer.take_entry(%s)" % cstr(a) for a in attrs)))
        else:
            out.append("        fit_with(%s, %s, %s, %s, keywords, MOJOLEARN_OP_PARTIAL_FIT%s);" % (lit, X, yy, w, extra))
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
    elif form == "self_call":
        # lane w620c (method_form): another operation that returns the model (Python's `return self`): its one
        # call_result, then the model
        out.append("    /// %s(%s): runs the method on the model and returns the model." % (shown_name, shown))
        out += keyword_doc(m)
        out.append("    %s &%s(%s) {" % (cls, name, params))
        out.append("        (void)call_result(%s, %s, %s, %s, keywords%s);" % (lit, X, yy, w, extra))
        out.append("        return *this;")
        out.append("    }")
    elif form == "result" and m.get("ragged"):
        # thin4-g1 (after thin3-core row 31, plan "ragged"): a RAGGED X taken as the caller's items (byte strings for a
        # U8 X, token-id sequences for an I64 X), each one entry of the call's array list named "X" (call_ragged: no
        # join, no lengths y here; was: X the items joined 1 x total and y their lengths, laid out by the caller)
        xname = dict(m.get("input_names_items") or []).get("X", "items")
        taken = {"keywords"} | set(INPUT_ORDER) | SCOPE_RESERVED | {"out"}
        arg = free_argument(cpp_name(xname, "argument"), taken)
        taken.add(arg)
        item = "std::string" if str(m.get("x_dtype") or "").upper() == "U8" else "std::vector<std::int64_t>"
        sig, named = ["const std::vector<%s> &%s" % (item, arg)], []
        for kw in m["python_positional"]:
            if kw in INPUT_ORDER:
                continue
            karg = free_argument(cpp_name(kw, "argument"), taken)
            taken.add(karg)
            sig.append("const Value &%s = Value()" % karg)
            named.append((kw, karg))
        sig.append("const Keywords &keywords = Keywords()")
        out.append("    /// %s(%s): %s, every output by name (Outputs: %s). %s: one %s per item (each lent for the "
                   "call; the core joins them)." % (
                       shown_name, ", ".join([xname] + [k for k, _ in named]), "answers",
                       ", ".join("%s %s" % (o["name"], o.get("dtype")) for o in (m.get("outputs") or [])) or
                       "the RESULT's fields", arg, "byte string" if item == "std::string" else "id sequence"))
        out += keyword_doc(m)
        out.append("    Outputs %s(%s) {" % (name, ", ".join(sig)))
        out.append("        return call_ragged(%s, %s, keywords%s);" % (
            lit, arg, (", {%s}" % ", ".join("{%s, &%s}" % (cstr(k), a) for k, a in named)) if named else ""))
        out.append("    }")
    elif form == "result" and m.get("pairs") and m.get("protocol") != "getitem":
        # thin4-g1 (THE PAIRS FORM, every splitter's split and split_window: manifest "pairs"): the core answers the
        # list of (train, test) pairs; the method answers them as Splits (detail::splits_of, nothing cut here; was:
        # Outputs of the four flat outputs train / train_ends / test / test_ends)
        out.append("    /// %s(%s): the (train, test) splits, in Python's order: each Split's train() and test() the core's "
                   "int64 row indices." % (shown_name, shown))
        out += keyword_doc(m)
        out.append("    std::vector<Split> %s(%s) {" % (name, params))
        out.append("        return detail::splits_of(call_result(%s, %s, %s, %s, keywords%s));" % (lit, X, yy, w, extra))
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
            first = (m.get("params") or [{"name": "ind"}])[0]
            key = first["name"]
            # (the argument rule: never the local `index` or `keywords`)
            arg = free_argument(cpp_name(key, "parameter"), {"index", "keywords"})
            # audit adopt-py (the Python template's getitem bug, in this layout too): the key in ITS stated type: a
            # text key (WaveletPacket[path]) a std::string; an index (a grid's ind) an int64. Was int64 for every
            # __getitem__, so a node path went to the core as a number and was refused
            texts = [t for t in str(first.get("value") or "int").split("|") if t != "None"] == ["str"]
            out.append("    Outputs %s(%s %s, const Keywords &keywords = Keywords()) {" % (
                name, "const std::string &" if texts else "std::int64_t", arg))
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
        # (audit r8-cpp-rust: the core answers a text-label fit's labels as its texts, DECIDED 2; a numeric read of them
        # is refused in words naming the text form, so the doc names that form, not a class index)
        index = (" (a model fitted on text labels answers its text labels: %s_text reads them; a numeric T is "
                 "refused for it)" % shown_name) if (m["output"].get("role") == "class_codes" and fit_takes_labels(e)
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
        kparams, knamed, kblock = value_args(m)
        kw_param = "keywords_given" if kblock else "keywords"  # (2026-12-16: `array_prelude` makes `keywords`)
        y_param = "const Input &y" if takes_y else ""
        y_arg = ", y" if takes_y else (", Input()" if knamed else "")
        kextra = with_extra(knamed)
        first = ", ".join(p for p in [x_param, y_param] + kparams if p)
        lead = first + ", " if first else ""
        # lane adapters-thin (THE LIST FORM, plan `list_form`; C++'s return type is one Matrix): a list-form method keeps
        # its one-array forms, whose dst call the CORE refuses for a fit of several outputs (in its words, naming the
        # list), and gains `<method>_outputs`, answering one Matrix per output (call_list; lane thin3-g1: the core writes
        # each output into its own Matrix, one dst per output, mojolearn_member_list_counts giving the columns: no RESULT
        # and no copy here; thin4-g1: another element type than the method's is converted by the core's RESULT read, as
        # before). (Deleted: split_refuse's counts read, call_split's column cut.)
        sb = plan.list_form(m)
        split = cpp_name(shown_name + "_outputs", "method") if sb else None
        if sb and not cpp_split_offered(m):
            raise Refused("cpp_template: %s.%s answers a list of outputs (list_form) but has no C++ companion form "
                          "(a keyword argument or a dtype from the block)" % (e["name"], m["name"]))
        if sb:
            out.append("    /// %s" % plan.split_doc(sb, split + "()", "whole"))
        if m["output_dtype_from_block"] or not matrix_element(e, m):
            # adapters4 (genfix4 G4-4): the model's own dtype (the core's OUTPUTS answer), never a fixed float32; lane
            # left-cpp (2026-12-10): an output whose dtype no Matrix element holds (RealSHT's C64 coefficients,
            # std::complex<float> through AnyArray::data; with pairs=True the core answers F32) is read the same way:
            # AnyArray in the dtype the core answers for the call. Before, the method was left out
            out.append("    AnyArray %s(%sconst Keywords &%s = Keywords()) {" % (name, lead, kw_param))
            out += array_prelude(kblock)
            out.append("        return call_rows_any(%s, %s, keywords%s%s);" % (lit, x_arg, y_arg, kextra))
        else:
            out.append("    template <class T = %s>" % element_of(e, m))
            out.append("    Matrix<T> %s(%sconst Keywords &%s = Keywords()) {" % (name, lead, kw_param))
            out += array_prelude(kblock)
            out.append("        return call_rows<T>(%s, %s, keywords%s%s);" % (lit, x_arg, y_arg, kextra))
        out.append("    }")
        if True:
            # (the Output overload takes the keyword arguments' place: its keywords travel in `keywords`. Compile round
            # 2026-12-10: it is offered beside positional keyword arguments too; an Output is not a Value, so
            # `f(X, out)` picks it. Before, a transform with a keyword (StandardScaler's copy) lost the caller's buffer.)
            lead = ", ".join(p for p in [x_param, y_param] if p)
            lead = lead + ", " if lead else ""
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
            out.append("    /// %s(X): the labels of a model fitted on TEXT labels, as those texts (the core's "
                       "text labels, read as it answers them; of a fit on several outputs rows() x cols() texts); a model fitted on numeric labels is "
                       "refused (its %s answers the labels themselves)." % (text, shown_name))
            out += keyword_doc(m)
            out.append("    LabelMatrix %s(const Input &X, %sconst Keywords &keywords = Keywords()) {" % (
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

def method_output_nested(o):
    """True when a METHOD's output is answered nested by the core and read by the one nested reader by its name: a
    split / list output (plan output "nested"), or, lane thin5-core D3 (plan.method_plan), an output with a tuple / list
    container (Session.shape, learning_rates), which the method plan marks "nested" (an estimator's methods are
    plans). (thin6-core: plan.output_container answers None, its call deleted.)"""
    return bool(o.get("nested")) or plan.output_plan(o)["nested"]


def attribute_nested(a):
    """True when an attribute is read NESTED (lane adapters-thin, K4: plan attribute "nested", any container in
    plan.CORE_CONTAINERS the core writes, records / named / ragged / rows_tuple included, MOJOLEARN_PRESENT_RESULT): `NestedValue name()`, the one nested reader."""
    return bool(a.get("nested")) and not a.get("state")


def keyed_state_cpp(a):
    """(C++ map type, expression) of a STATE attribute keyed by another (plan "keyed_states": SurvivalX's fitters_ by
    causes_): Model::keyed_states, the core's one answer (lane adopt-go-cpp, core-forms B1: mojolearn_estimator_present;
    was the keys read and the states read), or None. The key type is the stated one (plan.keyed_key)."""
    if not a.get("keyed_states"):
        return None
    ktype = plan.keyed_key(a, {"int": "std::int64_t", "str": "std::string", "float": "double"})
    return ("std::map<%s, Estimator>" % ktype, "keyed_states<%s>(%s)" % (ktype, cstr(a["name"])))


#: audit w632a: {Python class: C++ class} of every class estimators_hpp wrote (cleared by render)
CLASSES = {}


def state_class(o):
    """The C++ class of a "state" output's declared class (its kind_name) when estimators.hpp writes it, else None (the
    generic Estimator, its class the core's answer)."""
    return CLASSES.get(o.get("kind_name") or "")


def function_forms_cpp(f):
    """The detail::OutputForm items of a function (FunctionTable): NEW states and one handle (contract K8) and, lane
    adapters-thin, each output the core answers nested (`nested`: no dst, Outputs::nested: a split, a list and,
    thin6-core M1, a container output) and each sizes output the core cuts by and leaves (`sizes`: no dst, not
    offered), or [] when none. Fields: name, state_rows, handle, handle_family, given, nested, sizes. (lane thin3-g1,
    rows 16-17: a "state_family" output is answered by the core as int64 rows (family, handle), `state_rows`; its
    families output is the plan's sizes output: it leaves, never read.) (Deleted, lane thin6-g1: the kept container,
    kept_container, thin6-core M1; a flag by plan `bool_outputs`, the core's BOOL dtype now, thin6-core M3.)"""
    items = []
    sizes = set(f.get("sizes_outputs") or [])
    state_rows = set(f.get("state_rows_outputs") or [])

    def form(name, rows_of_states=False, handle=False, handle_family=0, given="", nested=False, is_sizes=False):
        return "{%s, %s, %s, %d, %s, %s, %s}" % (
            cstr(name), "true" if rows_of_states else "false", "true" if handle else "false", handle_family,
            cstr(given), "true" if nested else "false", "true" if is_sizes else "false")

    for o in f["outputs"]:
        # lane forms-a round 2 (lane wiring-core's function output keys): NEW states as the core's (family, handle)
        # rows (state_rows_outputs), one handle of a known family (handle_family / given_param)
        if o["name"] in sizes:
            items.append(form(o["name"], is_sizes=True))
            continue
        if o["name"] in state_rows or o.get("kind") == "state":
            # lane w632 (a parity defect: read_h5ad's adata, import_model's program, importers.onnx.read's graph): a
            # "state" output is ONE state as the core's [family, handle] words, the one-row form of the (family,
            # handle) rows; without its form the entry held no states, so the function's take_models answered an
            # empty vector and the state was never owned or freed. Now the caller's model of the state's own class
            # (Outputs::take_models), as Python's object of that class; once per call, no copy of data
            items.append(form(o["name"], rows_of_states=True))
            continue
        if "handle_family" in o:
            items.append(form(o["name"], handle=True, handle_family=int(o["handle_family"]),
                              given=o.get("given_param") or ""))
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
    if a.get("result") and not a.get("state"):
        # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name); lane w646
        # (method parity, as go_template.py's Model.AttributeResult): read once by Model::attribute_result as Outputs
        # (was not offered: "no C++ reader of its fields here yet"). A RESULT attribute that is also "state" falls to
        # the "state" form below (new models the caller owns), as Go's TypedEstimators.
        return "result", None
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
        # lm1 G5: a list of byte strings the core splits by its lengths block and serves as a LIST attribute; lane w660
        # (method parity, as Go's attributeByteItems and Rust's attribute_byte_items): read item by item as stored,
        # Model::byte_items_attribute. Was LEFT: "a lengths block the manifest names no reader of" (5). The branch is
        # where that refusal was, so only those attributes take the new form
        return "byte_items", None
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
    if dtype == "ESTIMATOR" and rank == 0:
        # lane w660 (method parity, as Go's attributeEstimator): ONE model the attribute holds (a decode session's
        # state, an optimizer's lr_schedule), a new one the caller owns, std::nullopt for None
        # (Model::estimator_attribute). Was LEFT: "dtype ESTIMATOR has no C++ element type" (14). Placed just before that
        # refusal (ESTIMATOR is no ELEMENT), so only those attributes take the new form; a list of models stays the
        # "state" form above
        return "estimator", None
    if dtype not in ELEMENT:
        return None, "C++ runtime: dtype %s has no C++ element type" % dtype
    if a["optional_number"]:
        return ("optional_integer" if a["optional_number"] == "int" else "optional_number"), None
    if rank == 0:
        return ("integer" if dtype in ("I32", "I64") else "number"), None
    if rank in (1, 2):
        return "matrix", ELEMENT[dtype]
    return None, "C++ runtime: an attribute of rank %s has no C++ form in this pass" % rank


def attribute_lines(cls, a, form, element, names):
    name = cpp_name(a["name"], "attribute")
    # (ModelPlan.family, HostForest.estimator: their own names, the runtime's are member_family / estimator_name; a
    # runtime Model member's name fails generation, NameClash)
    member_claim("class %s" % cls, names, name, "attribute %s" % a["name"])
    out = ["    /// %s: %s%s" % (a["name"], comment(a.get("doc", "")), renamed_note(a["name"], name))]
    key = cstr(a["name"])
    if form == "class_value":
        out.append("    /// The class's constant (no core read).")
        out.append("    static constexpr const char *%s() noexcept { return %s; }" % (name, cstr(str(a["class_value"]))))
    elif form == "param":
        out.append("    /// The construction value (get_params()[%s]: the record, no fitted read)." % key)
        out.append("    Value %s() { return param_attribute(%s); }" % (name, key))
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
    elif form == "result":
        # lane w646 (method parity): ONE mojolearn_estimator_result read (Model::attribute_result), its fields by name
        out.append("    /// Its fields by name (Outputs: get / text / nested); a field of fitted estimators holds new models "
                   "the caller owns (take_models).")
        out.append("    Outputs %s() { return attribute_result(%s); }" % (name, key))
    elif form == "keyed_states":
        ctype, expr = a["_keyed_cpp"]
        out.append("    /// Python's dict of new models keyed by %s (one core answer)." % a["keyed_states"])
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
            out.append("    /// Python's %s as the core presents it (one present(): its fitted fields as presented, its "
                       "settings as get_params writes them, each an Outputs::Entry)." % comp.get("class"))
            out.append("    struct %s {" % struct)
            out += ["        Outputs::Entry %s;" % cpp_name(f, "composed field") for f in list(fields) + list(params)]
            out.append("    };")
        # audit adopt-go-cpp (core-forms B1): ONE present() of the attribute, each member the answer's entry of its
        # Python key, moved out (was one stored_attribute per field and one get_param per setting, 1 + 2k C calls)
        reads = ["answer.take_entry(%s)" % cstr(k) for k in list(fields) + list(params)]
        out.append("    %s %s() {" % (struct, name))
        out.append("        Outputs answer = present(%s);" % key)
        out.append("        return %s{%s};" % (struct, ", ".join(reads)))
        out.append("    }")
    elif form == "stored":
        out.append("    /// Its dtype is the read's (F64, I64 or TEXT per call): read as stored (Outputs::Entry).")
        out.append("    Outputs::Entry %s() { return stored_attribute(%s); }" % (name, key))
    elif form == "state":
        out.append("    /// New models the caller owns (one, or one per item), each of its own class as the core keeps it.")
        out.append("    std::vector<Estimator> %s() { return estimators_attribute(%s); }" % (name, key))
    elif form == "estimator":
        # lane w660: the one model an ESTIMATOR attribute holds (attribute_form "estimator")
        out.append("    /// A new model of its own class that the caller owns; std::nullopt when Python holds None.")
        out.append("    std::optional<Estimator> %s() { return estimator_attribute(%s); }" % (name, key))
    elif form == "byte_items":
        # lane w660: a list of byte strings (attribute_form "byte_items")
        out.append("    /// One byte string per item, as stored.")
        out.append("    std::vector<std::vector<std::uint8_t>> %s() { return byte_items_attribute(%s); }" % (name, key))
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
    elif form in ("optional_integer", "optional_number"):
        # lane w698c (plan.optional_number): one number that may be Python's None
        out.append("    /// std::nullopt when Python holds None.")
        ctype = "std::int64_t" if form == "optional_integer" else "double"
        out.append("    std::optional<%s> %s() { return number_or_none<%s>(%s); }" % (ctype, name, ctype, key))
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
            if m.get("public_taken"):
                # lane left-cpp (2026-12-10, plan `public_taken`): Python's one name for two core methods (Conv2d's
                # forward on arrays and forward_tensor on a tape tensor id, both Python's `forward`, chosen by the
                # argument's type): C++ offers the second by its core name, forward_tensor (its docs say so). Before,
                # it was left out (its C++ name met the first's)
                m = dict(m, public=m["name"])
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
    return ["    /// %s(X): Python's %s, lazily: one window of at most %d splits read from the core at a time (%s), "
            "each item one (train, test) split; walk it with next(std::vector<Split> &). It views X and this model: "
            "keep both alive while you walk it."
            % (m["public"], m["public"], chunk, window["name"]),
            "    Windows %s(const Input &X, const Keywords &keywords = Keywords()) {" % name,
            "        const std::int64_t total_ = detail::count_of(%s(X), %s);" % (method_name(total), cstr(count)),
            "        return Windows([this, X, keywords](std::int64_t start_, std::int64_t count_) {",
            "            Keywords window_ = keywords;",
            "            window_.set(\"start\", start_).set(\"count\", count_);",
            "            return %s(X, window_);" % method_name(window),
            "        }, total_, %d);" % chunk,
            "    }"]


def varargs_constructors(e, cls, other_form):
    """lane w664 (the manifest's class-level "varargs", plan `varargs_param`: Sequential's `layers`): two constructors
    beside the plain one, `Sequential({nn::Linear(...), nn::ReLU()}, params)` (a std::initializer_list of the models'
    Nested references, as Value::estimators takes them) and `Sequential(a, b, c)` (a variadic template of models,
    detail::varargs_items_v: at least one model, never one of the class itself, so neither the copy / move constructor
    nor the Params, Adopted or plain constructor meets it). Both set the list field to the ONE estimator-list value
    `params.layers = Value::estimators({...})` sets (detail::with_items): the same C call; nothing per item but the handle.
    The items are declarations the core copies at construction: temporaries (rvalues) are fine. `other_form`: the class
    has a data, held, delivered, named-array or required construction: no varargs form (none has today). Every other
    class: no line."""
    vp = e.get("varargs_param")
    if vp is None or other_form:
        return []
    field = field_name(vp["name"], bool(e.get("kwargs")))
    return [
        "    /// The %s as the arguments (Python's %s(*%s)): %s({a, b, c}, params) or %s(a, b, c); one list of handles, "
        "the value params.%s = Value::estimators({...}) sets (leave that field unset). They are declarations the core "
        "copies at construction: temporaries are fine." % (vp["name"], e["name"], vp["name"], cls, cls, field),
        # (the argument is `items`, never the parameter's name: `layers` would shadow the member layers())
        "    explicit %s(std::initializer_list<Nested> items, Params params = Params()) : Model(%s, detail::with_items("
        "params, params.%s, items, %s, %s).pack()) {" % (cls, cstr(e["name"]), field, cstr(e["name"]),
                                                         cstr(vp["name"])),
        "    }",
        "    template <class First, class... Rest, std::enable_if_t<detail::varargs_items_v<%s, First, Rest...>, int> = 0>"
        % cls,
        "    explicit %s(const First &first, const Rest &...rest) : %s({Nested(first), Nested(rest)...}) {" % (cls, cls),
        "    }"]


def sequence_lines(e, cls, names):
    """lane w664a (the manifest's "sequence_of", plan `sequence_of`: Sequential.layers): Python's len(model) and
    model[i] in C++'s protocol idiom (PROTOCOL_NAMES: len -> size, getitem -> at), over that method's answer: size() the
    count of the items of the core's list (the RESULT's root, whose items detail::read_result makes the entries "0",
    "1", ...), at(i) item i (from 0) as the one nested reader built it (a NestedValue: a layer's tuple). Each is one
    call of the method, as Python's len(model) is; nothing is counted or built here. Every other class: no line."""
    seq = e.get("sequence_of")
    m = next((m for m, form in e.get("cpp_methods") or [] if m["name"] == seq and form == "result"
              and not m.get("protocol")), None) if seq else None
    if m is None:
        return []
    if any(x.get("protocol") in ("len", "getitem") for x, _form in e["cpp_methods"]):
        raise ValueError("cpp_template: %s states sequence_of %s and a len / getitem protocol method: both would be its "
                         "size() / at()" % (e["name"], seq))
    get = method_name(m)
    claim("class %s" % cls, names, "size", "the length of %s (sequence_of)" % m["name"])
    claim("class %s" % cls, names, "at", "the item of %s (sequence_of)" % m["name"])
    return ["    /// Python's len(model): the number of items %s() answers (the core's list)." % get,
            "    std::int64_t size() { return static_cast<std::int64_t>(%s().size()); }" % get,
            "    /// Python's model[i]: item i (from 0) of %s(), as the core nests it (a layer's tuple)." % get,
            "    NestedValue at(std::int64_t i) { return %s().take_nested(std::to_string(i)); }" % get]


def class_lines(e, top, left_classes=None):
    cls = cpp_name(e["name"], "estimator")
    claim("namespace mojolearn", top, cls, "estimator %s" % e["name"])
    # the forms test's typed construction (forms_typed_cpp): the class and its Params' kwargs rule
    TYPED_FORMS["estimators"][e["name"]] = {"cls": cls, "kwargs": bool(e.get("kwargs"))}
    names = {n: reserved_word(n) for n in SCOPE_RESERVED}
    names.update({n: model_member_word(n) for n in MODEL_MEMBERS})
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
    # lane thin4-g1 (D4, docs-once): THE TABLE X said once for the class (was one line on every method taking X)
    table = [m["public"] for m, _form in e.get("cpp_methods") or [] if m.get("x_table")]
    table_doc = (["///", "/// The X of %s may be a mojolearn::Table (numbers, texts and categorical columns, "
                  "MOJOLEARN_X_TABLE): its columns are lent for the call." % ", ".join(table)] if table else [])
    out = ["/// %s" % comment(e["doc"]),
           "///",
           "/// Role: %s. Kernels exist for: %s (modes: %s); every model runs on the column of the linked core library "
           "(mojolearn::column()).%s%s" % (e["role"], ", ".join(e.get("devices", [])), ", ".join(e.get("modes", [])),
                                           made_by, renamed_note(e["name"], cls))] + table_doc + [
           "class %s : public Model {" % cls,
           "public:"]
    # (lane thin6-g1, docs once: the members every class has, Params, the plain constructor, python_class,
    # has_model_file / file_format and the Adopted constructor, are documented once on Model in mojolearn.hpp)
    out += params_struct(e, e["params"], "Params", "    ", cls, lend=True, kwargs=bool(e.get("kwargs")))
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
        out.append("    /// A new unfitted model (its required parameters must be set).")
        out.append("    explicit %s(const Params &params) : %s {" % (cls, base))
    else:
        out.append("    explicit %s(const Params &params = Params()) : %s {" % (cls, base))
    if not named_only:
        for p, _m in held:
            # lane adapt2 (nn2b2 W1): the arrays kept (the core wrote them into its block in the construction's call)
            out.append("        held_ = params.%s;" % field_name(p["name"], bool(e.get("kwargs"))))
        out.append("    }")
    varargs = varargs_constructors(e, cls, named_only or by_data or bool(held) or bool(e["dict_delivered"])
                                   or required)
    if varargs:
        # (the forms test's varargs check, forms_typed_cpp: the list field the two forms set)
        TYPED_FORMS["estimators"][e["name"]]["varargs"] = field_name(e["varargs_param"]["name"],
                                                                    bool(e.get("kwargs")))
    out += varargs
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
    # (lane g1-size2: the class's constants on one line; documented once on Model)
    consts = "    static constexpr const char *python_class = %s;" % cstr(e["name"])
    if e["model_file"] is not None:
        # W2-GEN T-CR (ABI 11, manifest "model_file" / "model_format"): the core's model file for this class, or none
        fmt = e.get("model_format")
        consts += " static constexpr bool has_model_file = %s;" % ("true" if e.get("model_file") else "false")
        consts += " static constexpr const char *file_format = %s;" % (cstr(fmt) if isinstance(fmt, str) and fmt
                                                                       else "nullptr")
    out.append(consts)
    if e["model_file"] is not None:
        if not e.get("model_file"):
            # Python has no model file for it: no model-file save here either (the block form, save_blob(), stays,
            # inherited). Audit left-cpp: the runtime's forms are save_model / save_blob now, so a class with Python's
            # own save (Program.save(path), SCVI.save) offers it beside them, nothing hidden and no forwarding member
            out.append("    /// No model file for this class: save_blob() gives the block form only.")
            out.append("    std::vector<unsigned char> save_bytes() = delete;")
            out.append("    void save_model(const std::string &path) = delete;")
    out.append("    explicit %s(detail::Adopted adopted) { adopt(std::move(adopted), python_class); }" % cls)
    # lane del-g1 (core12): no "closed_text" override: Model::require() asks mojolearn_estimator_closed_text
    for ce, method in e.get("cpp_constructors") or []:
        # lane wire-gen (C56): Python's classmethod constructor, made by the ENTRY's name (its own params and checks)
        try:
            ident = cpp_name(method, "constructor")
            # (CausalLM.load, SCVI.load, Sequential.load: "load" is no Model member, so offered; a runtime Model
            # member's name fails generation, NameClash)
            member_claim("class %s" % cls, names, ident, "constructor %s" % ce["name"])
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
    session = any(m["calls_functions"] for m, _form in e["cpp_methods"])
    if session:
        # lane w885: the library's modules on the session's tensors (s.fft().rfft(x)), defined in session_functions.hpp;
        # a method of a module's name (fft, interpolate) takes its keywords, the module's functions none
        methods = {method_name(m) for m, _form in e["cpp_methods"]}
        out.append("    // The library's functions on this session's tensors, a module each, by their references' names: "
                   "s.fft().rfft(x).")
        out.append("    // functions() holds the top-level ones. Defined in <mojolearn/session_functions.hpp>: include it to "
                   "call them.")
        for root in SESSION_ROOTS:
            word = cpp_name(root, "module") if root else "functions"
            if word not in methods:
                member_claim("class %s" % cls, names, word, "the functions of module %s" % (root or "(top level)"))
            out.append("    session_functions::%s %s();" % (session_class((root,) if root else ()), word))
        # lane w897: an estimator of any generated class in the session, one member for them all: its class names it, its
        # own params struct says its settings
        member_claim("class %s" % cls, names, "make", "an estimator of this session")
        out.append("    /// An estimator in this session, by its class: `auto pca = s.make<mojolearn::PCA>(params); "
                   "pca.fit(x);`. Any other setting by its name in `keywords`.")
        out.append("    template <class E> SessionEstimator make(const typename E::Params &params = typename E::Params(), "
                   "const Keywords &keywords = Keywords());")
    # lane FIX-TEMPLATES: a method or attribute C++ cannot name or map is LEFT with its reason, never a raise
    for m, form in e["cpp_methods"]:
        if by_data and m is data_fit:
            continue  # its constructor runs it (construct_input data)
        # (lane g1-size2: no blank line between members; each member's doc is on its line, trail_docs)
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
            if session and any(root and method_name(m) == cpp_name(root, "module") for root in SESSION_ROOTS):
                # (lane w885: no default for its keywords, so that s.fft() is the module's functions)
                mlines = [t.replace("const Keywords &keywords = Keywords())", "const Keywords &keywords)") for t in mlines]
            if mlines and not mlines[0].startswith("private:"):
                # lane forms-a round 2: the method keys' doc lines (x_rank4, fit_keywords_of, exog_rows)
                mlines = method_forms_doc(m) + mlines
            out += mlines
            if (m.get("sparse") or {}).get("output") in ("same", "csr") and form != "admit":
                # lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): the overload for a SparseMatrix X,
                # answered in CSR form (Model::call_sparse reads the RESULT's parts; X's structure when the core keeps it)
                lit = method_literal(m, form).replace(FORMS[m["output"]["form"]], "MOJOLEARN_OUTPUT_RESULT", 1)
                out += ["    /// %s of a SparseMatrix X: the answer in CSR form (same_structure: X's own indices and "
                        "indptr)." % m["public"],
                        "    SparseResult %s(const SparseMatrix &X, const Keywords &keywords = {}) {" % method_name(m),
                        "        return call_sparse(%s, X, keywords);" % lit,
                        "    }"]
                if (m["op"] == "FIT" and m.get("fit_output") is not None
                        and any(i["name"] == "y" for i in m.get("inputs") or ())):
                    # audit w481a: a fit method that takes y keeps it for a SparseMatrix X too (HighlyVariableGenes'
                    # batch labels), as its dense overload does; the overload above sends none
                    out += ["    /// %s of a SparseMatrix X and its y: the answer in CSR form." % m["public"],
                            "    SparseResult %s(const SparseMatrix &X, const Input &y, const Keywords &keywords = {}) {"
                            % method_name(m),
                            "        return call_sparse(%s, X, y, keywords);" % lit,
                            "    }"]
            if m.get("csr_answer") and form == "rows":
                # an answer the model's settings make a CSR matrix (manifest "csr_answer": sparse_output, sparse_threshold,
                # dense_output): the companion that returns it (Model::call_csr); the method itself returns a Matrix and
                # refuses a CSR answer in words that name this one
                lit = method_literal(m, form).replace(FORMS[m["output"]["form"]], "MOJOLEARN_OUTPUT_RESULT", 1)
                takes_y = any(i["name"] == "y" for i in m.get("inputs") or ())
                out += ["    /// %s when its answer is a sparse matrix, as the model's settings make it: the CSR parts."
                        % m["public"],
                        "    SparseResult %s_csr(const Input &X, %sconst Keywords &keywords = {}) {"
                        % (method_name(m), "const Input &y = Input(), " if takes_y else ""),
                        "        return call_csr(%s, X, %s, keywords);" % (lit, "y" if takes_y else "Input()"),
                        "    }"]
        except (Refused, KeyError) as why:
            if left_classes is not None:
                left_classes.add((e["name"], m["name"]))
            out.append("    // LEFT: %s.%s: %s" % (e["name"], m["name"], comment(why)))
    out += sequence_lines(e, cls, names)
    for a, form, element in e["cpp_attributes"]:
        # (lane thin6-g1: the accessors one after another, each its doc and one line: no blank line between them)
        if form == "keyed_states":
            a = dict(a, _keyed_cpp=keyed_state_cpp(a))
        try:
            out += attribute_lines(cls, a, form, element, names)
            if a.get("sparse_form"):
                # audit w1107a: coef_ after sparsify(), read nested as a CSR container attribute is
                name = cpp_name(plan.sparse_accessor(a["name"]), "attribute")
                member_claim("class %s" % cls, names, name, "attribute %s (sparse form)" % a["name"])
                out.append("    /// %s" % comment(plan.SPARSE_FORM_DOC % a["name"]))
                out.append("    NestedValue %s() { return nested_attribute(%s); }" % (name, cstr(a["name"])))
        except (Refused, KeyError) as why:
            out.append("    // LEFT: %s.%s: %s" % (e["name"], a["name"], comment(why)))
    out.append("};")
    return trail_docs(fold_bodies(out))


#: a class member's signature opening its body, at the class's indent (fold_bodies)
_MEMBER_OPEN = re.compile(r"^    [^ /].*[^=] \{$")
_TEMPLATE_HEAD = re.compile(r"^    template <.*>$")
#: the most statements fold_bodies puts on one line (a fit's `fit_with(...); return *this;`)
_FOLD_STATEMENTS = 3
#: the same for a class of functions.hpp whose members differ in their data alone (a frozen distribution's methods, an
#: object's): the held values set, the method's row and table, its one call
_FOLD_ROWS = 7


def _simple_statement(body):
    """True for a body line of exactly one simple statement at the member's body indent (no nested block opened)."""
    return (body.startswith("        ") and body[8:9] not in (" ", "/", "") and body.endswith(";")
            and body.count("{") == body.count("}"))


def fold_bodies(lines, statements=_FOLD_STATEMENTS):
    """THE ONE-LINE MEMBERS (lane thin6-g1, decided item 7): every member function of a generated class whose body is
    at most three simple statements (or empty) is written on its signature's line, `sig { s1; s2; }` (`sig {}`), and a
    `template <...>` head joins the line it heads, as the accessors already were: the same declarations, a third of
    the lines. A nested struct, a class, an enum or anything at another indent passes as it is. (lane g1-size2: up to
    three statements, was one: a fit's `fit_with(...); return *this;` is one line.)"""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if _TEMPLATE_HEAD.match(line) and i + 1 < len(lines) and lines[i + 1].startswith("    ") \
                and lines[i + 1][4:5] not in (" ", "/", "") and not lines[i + 1].startswith("    template "):
            lines = lines[:i] + [line + " " + lines[i + 1][4:]] + lines[i + 2:]
            continue
        opens = _MEMBER_OPEN.match(line) and not re.match(r"^    (struct|class|enum|union|namespace)\b", line)
        if opens and i + 1 < len(lines) and lines[i + 1] == "    }":
            out.append(line + "}")
            i += 2
            continue
        if opens:
            n = 1
            while n <= statements and i + n < len(lines) and _simple_statement(lines[i + n]):
                n += 1
            if 1 < n and i + n < len(lines) and lines[i + n] == "    }":
                out.append("%s %s }" % (line, " ".join(b.strip() for b in lines[i + 1:i + n])))
                i += n + 1
                continue
        out.append(line)
        i += 1
    return out


#: a member written on one line at the class's indent (after fold_bodies): a function, a constant, a deleted one
_ONE_LINE_MEMBER = re.compile(r"^    [^ /].*(\}|;)$")


def trail_docs(lines):
    """THE DOC ON ITS MEMBER'S LINE (lane g1-size2; Andrew: "Rust, Go and C++ should drop to about a third of their
    size"): the `///` lines right above a one-line member become that member's trailing `///<` comment (doxygen's
    after-member form: the same documentation), joined into one sentence run. A member of several lines, a nested
    struct, an access label or a `//` comment keeps its doc above it."""
    out, i = [], 0
    while i < len(lines):
        j = i
        while j < len(lines) and lines[j].startswith("    ///") and not lines[j].startswith("    ///<"):
            j += 1
        if j > i and j < len(lines) and _ONE_LINE_MEMBER.match(lines[j]) and "///" not in lines[j] \
                and not re.match(r"^    (public|private|protected):", lines[j]):
            text = " ".join(x[7:].strip() for x in lines[i:j] if x[7:].strip())
            out.append("%s  ///< %s" % (lines[j], text) if text else lines[j])
            i = j + 1
            continue
        out.append(lines[i])
        i += 1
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
            "#include <algorithm>", "#include <cstdint>", "#include <optional>", "#include <string>",
            "#include <string_view>", "#include <vector>", "",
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
    # lane w885: the classes of a session's functions (session_functions.hpp), which Session's accessors name
    SESSION_ROOTS[:] = sorted(plan.session_names(plans["functions"])[0]) + [""]
    out += ["class SessionEstimator;", "namespace detail {", "class SessionFunctions;", "} // namespace detail",
            "namespace session_functions {"]
    out += ["class %s;" % session_class((root,) if root else ()) for root in SESSION_ROOTS]
    out += ["} // namespace session_functions", ""]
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
            # audit w632a: the classes written, by Python name: a function that answers ONE new state of one of them
            # returns that class (function_lines `state_class`)
            CLASSES[e["name"]] = cpp_name(e["name"], "estimator")
        except (Refused, KeyError) as why:
            left_classes.add(e["name"])
            out.append("// LEFT: %s: %s" % (e["name"], comment(why)))
        out.append("")
    out += ["} // namespace mojolearn", "", "#endif // MOJOLEARN_CPP_ESTIMATORS_HPP"]
    return no_unused_parameters(OUT_ESTIMATORS, "\n".join(out) + "\n")


class UnusedParameter(Exception):
    """A generated function names a parameter its body never reads (lane fix-cpp-args, 2026-12-10: the conformal fit
    took X_train and y_train and sent only fit_params_arrays, the caller's data dropped without a word). Generation
    FAILS naming the function and the parameter: every parameter is sent under its core name, or written unnamed with
    the comment Python's reason gives (`/* y: ignored, as Python ignores it */`). Not a Refused (nothing catches it)."""


#: a C++ string or character literal (its contents are not code: a key "X_train" is not a use of X_train)
_CPP_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
#: a line whose first word opens a statement or a declaration that is not a function definition
_NOT_A_DEFINITION = {"if", "for", "while", "switch", "catch", "return", "else", "do", "case", "throw", "using",
                     "typedef", "static_assert", "namespace", "class", "struct", "enum", "union", "friend", "#"}
#: the head of a function definition: an optional template header, the return type and qualifiers (no `=`, no
#: parenthesis, no brace), the function's name (operator() and operator[] included), its opening parenthesis
_DEFINITION_HEAD = re.compile(r"\s*(?:template\s*<[^()]*?>\s*)?[^()=;{}]*?\b(operator\s*(?:\(\s*\)|\[\s*\]|[^\w\s(]+)"
                              r"|[A-Za-z_~]\w*)\s*\(")


def _code_only(line):
    """`line` as code: its string and character literals emptied, its /* */ and // comments removed. One scan from
    the left (an apostrophe in a comment, Python's, opens no literal; a // in a string opens no comment)."""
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
            lit = _CPP_LITERAL.match(line, k)
            if lit:
                out.append(line[k] * 2)
                k = lit.end()
                continue
        out.append(line[k])
        k += 1
    return "".join(out)


def _closing(text, start, opening, closing):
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


def _parameter_names(params):
    """The NAMED parameters of a parameter list's text (code only): split at the top-level commas, each one's
    default cut; an unnamed one (`const Input &`, `double`, `std::int64_t`) gives no name."""
    parts, depth, cur = [], 0, ""
    for ch in params:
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
        depth, cut = 0, len(part)
        for k, ch in enumerate(part):
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            elif ch == "=" and depth == 0:
                cut = k
                break
        decl = part[:cut].strip()
        found = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*$", decl)
        if not decl or decl == "void" or not found:
            continue
        before = decl[:found.start()].rstrip()
        if not before or before.endswith("::") or set(before.split()) <= {"const", "volatile"} or found.group(1) in {
                "int", "long", "short", "char", "double", "float", "bool", "unsigned", "signed"}:
            continue  # (a type alone: an unnamed parameter)
        names.append(found.group(1))
    return names


def unused_parameters(text):
    """Every (line number, function, parameter) of `text`'s function definitions whose body (the initializer list
    included) never names a parameter of its own, read from the emitted text itself: a definition is one line opening
    with its head and parameter list and its body's `{`; the body runs to its matching `}`. String literals and
    comments are not uses."""
    lines = text.split("\n")
    code = [_code_only(line) for line in lines]
    found = []
    i = 0
    # (one pass over the emitted lines, at generation: a body found is skipped whole, so the scan is serial by nature)
    while i < len(lines):
        line = code[i]
        first = re.match(r"\s*(#|\w+)", line)
        head = _DEFINITION_HEAD.match(line) if first else None
        if head is None or first.group(1) in _NOT_A_DEFINITION:
            i += 1
            continue
        open_ = head.end() - 1
        close = _closing(line, open_, "(", ")")
        rest = line[close + 1:] if close >= 0 else ""
        # (the body's `{`: the first one outside parentheses, past an initializer list's Model("X", {...}))
        brace, depth = -1, 0
        for k, ch in enumerate(rest):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "{" and depth == 0:
                brace = k
                break
        if close < 0 or (brace < 0 and ";" not in rest):
            # (audit fix-cpp-args: a head whose parameter list or body does not open on its line would be a function
            # the scan cannot see: generation fails rather than pass it unread)
            raise UnusedParameter("cpp_template: line %d: %s's head does not hold its whole parameter list and its "
                                  "body's `{` (or its `;`) on one line; the unused-parameter scan reads one-line "
                                  "heads only" % (i + 1, head.group(1)))
        if brace < 0 or rest[:brace].strip().startswith(("=", ";")) or ";" in rest[:brace]:
            i += 1
            continue
        # the body: from the parameter list's end to the `}` matching the body's `{`, over the lines it takes
        body, depth, j = rest[:brace], 0, i
        segment = rest[brace:]
        while True:
            for k, ch in enumerate(segment):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        body += segment[:k + 1]
                        break
            else:
                body += segment + "\n"
                j += 1
                if j >= len(lines):
                    break
                segment = code[j]
                continue
            break
        for name in _parameter_names(line[open_ + 1:close]):
            if not re.search(r"\b%s\b" % re.escape(name), body):
                found.append((i + 1, head.group(1), name))
        i = j + 1
    return found


def no_unused_parameters(path, text):
    """`text` when no function it defines names a parameter its body does not use; else generation FAILS
    (UnusedParameter), naming each one."""
    unused = unused_parameters(text)
    if unused:
        raise UnusedParameter("cpp_template: %s: %d named parameter(s) the generated body never sends: %s. Send each "
                              "under its core name, or write it unnamed with the reason Python ignores it" % (
                                  path, len(unused), "; ".join("line %d %s(... %s ...)" % u for u in unused[:20])))
    return text


# ---- functions ----------------------------------------------------------------------------------------------------

def function_reason(f):
    """Why C++ does not offer function `f` in this pass, or None."""
    if f.get("c_pending"):
        return "C path: %s" % f["c_pending"]
    # (2026-12-14: an optional in-place array (fft.fft's / fft.fftn's out=) is not taken by the C++ wrapper, which gets
    # the answer back instead: function_lines drops it from the arrays. Lane w682a: a REQUIRED in-place array (nn.init's
    # tensor, clip_grad_norm_'s grads) is taken as the caller's writable mojolearn::InOut (mojolearn.hpp), so the
    # function is offered; before, "the C++ runtime passes arrays read-only in this pass" left every such function out
    # of C++ while the other languages offered it. Lane w620c closed the same gap with a read-only Input; the InOut,
    # made only from non-const storage, replaces it. Its doc line says the array is written)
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


#: how a function's one number is read from its call, by the C++ type it returns (a rank-0 field's value is its entry's
#: `number`, whatever its dtype)
RANK_ZERO_TYPES = {"double": "%s.scalar(std::size_t{0})",
                   "std::int64_t": "static_cast<std::int64_t>(%s.scalar(std::size_t{0}))",
                   "bool": "%s.scalar(std::size_t{0}) != 0.0"}


def rank_zero_type(output):
    """The C++ type of a function's one output that is a number by its row (a data output of shape []), else None: a scalar
    in, a scalar out, as SciPy and scikit-learn return it (fhtoffset, band_stop_obj, kaiser_beta, kaiser_atten and density
    take or answer nothing but one number). An output whose rank follows the call's arrays has another shape and stays an
    array, one element or many (AnyArray); so does one whose dtype the core answers a call ("entry")."""
    if output["kind"] != "data" or output.get("shape") != "[]" or output.get("list") or output.get("per_item"):
        return None
    if output.get("text") == "bool":
        return "bool"
    if output.get("text"):
        return None
    return {"F64": "double", "F32": "double", "I64": "std::int64_t", "I32": "std::int64_t"}.get(
        str(output.get("dtype")).upper())


def function_lines(f, scope_names, scope, mode=None):
    """The C++ wrapper of one function. A "tree_filled" function (digest(value)) is written twice (`mode` "array": the
    source array as an Input; then "tree": any other value as ONE TREE, a Value): the name and the params struct are
    claimed by the first."""
    if f["tree_filled"] and mode is None:
        return (function_lines(f, scope_names, scope, "array") + [""] +
                function_lines(f, scope_names, scope, "tree"))
    name = cpp_name(f["name"], "function")
    if mode != "tree":
        # (lane w705b: member_claim, so stats.norm.std is offered: a function named std hides no namespace)
        member_claim(scope, scope_names, name, "function %s" % f["path"])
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
    arrays = {a["name"]: a for a in f["arrays"]}
    in_signature = [s["name"] for s in f["signature"] if s["array"]]
    order = in_signature + [a["name"] for a in f["arrays"] if a["name"] not in in_signature]
    # an optional in-place array (an out= the caller may give) is not taken here: the answer comes back (function_reason)
    order = [a for a in order if not (arrays[a].get("inplace") and arrays[a].get("optional"))]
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
                                                "keywords": 1, "params": 1, "keys": 1, "item": 1, "count": 1, "row": 1, name: 1}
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
        # lane w682a: a required in-place array is the caller's WRITABLE array (mojolearn::InOut, made only from
        # non-const storage; it converts to the Input the call sends, the same pointer), so the core writes the
        # caller's own elements (an optional one, out=, was dropped from `order` above)
        writable = bool(spec.get("inplace"))
        if spec.get("named"):
            kind = "const std::vector<std::pair<std::string, %s>> &" % ("InOut" if writable else "Input")
            empty = "{}"
        elif spec.get("or_array"):
            # lane w779 (griddata's xi): one array itself, or `{x, y}`, the key once per array (objects.hpp Points)
            kind, empty = "const Points &", "Input()"
        elif spec.get("list"):
            kind = "const std::vector<%s> &" % ("InOut" if writable else "Input")
            empty = "{}"
        elif writable:
            kind, empty = "const InOut &", "InOut()"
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
    answers = OBJECT_ANSWERS.get(f["path"])
    # `tail`: the wrapper's last statement, %s the call (FunctionTable::run)
    if answers is not None:
        # lane w779 (plan.object_answers: make_interp_spline and its like): the object that holds the outputs, whose rules
        # read the values given
        ret = cpp_name(answers["makes"], "object")
        tail = "return %s::answered(row, values, %%s);" % ret
        returns = "the %s that holds %s (array(\"c\"))" % (ret, ", ".join(o["name"] for o in outputs))
    elif one is not None and (one["kind"] == "scalar" or rank_zero_type(one) is not None):
        # audit w1033a: one number the core answers in a RESULT because it may carry warnings (log_loss,
        # brier_score_loss) is the same number to the caller: a rank-0 field's value is its entry's `number`
        ret = "double" if one["kind"] == "scalar" else rank_zero_type(one)
        tail = "return %s;" % RANK_ZERO_TYPES[ret]
        returns = "the %s %s" % ("flag" if ret == "bool" else "number", one["name"])
    elif one is not None and one["kind"] == "state" and not one.get("list"):
        # audit w632a (read_h5ad's adata, import_model's program, importers.onnx.read's graph): ONE new state, the
        # caller's model of the output's declared class (kind_name) as Python returns it, so `auto d =
        # read_h5ad(path); d.get(...)` is what a user writes (a vector of one was not); owned and freed once by that
        # model (Model's move-only rule), made once per call from the state the RESULT already holds: no data copied
        cls = state_class(one)
        ret = "::mojolearn::%s" % cls if cls else "Estimator"
        tail = "return %%s.take_model<%s>(%s);" % (ret, cstr(one["name"]))
        returns = "the new %s %s" % (cls or "model (of its own class)", one["name"])
    elif one is not None and (one["kind"] == "state" or str(one.get("dtype")).upper() == "ESTIMATOR"):
        # ABI 11 (a function Python returns an estimator from: from_nmtran, check_cv, get_scorer): NEW states the caller
        # owns, as models of their own classes (an AnyArray of their handles would leave them unowned)
        ret, tail = "std::vector<Estimator>", "return %%s.take_models(%s);" % cstr(one["name"])
        returns = "the new models %s (each of its own class)" % one["name"]
    elif one is not None and one["kind"] in ("array", "data") and str(one.get("dtype")).upper() == "TEXT":
        ret, tail = "std::vector<std::string>", "return %%s.texts(%s);" % cstr(one["name"])
        returns = "the texts %s" % one["name"]
    elif one is not None and one["kind"] in ("array", "data") and one.get("text") in ("utf8", "json", "json_tuple"):
        # lane thin3-g1 (row 32): a U8 output of UTF-8 / JSON text, which the core answers as ONE TEXT value (its
        # trailing NULs dropped): that text (a JSON document's text: parsing it is the caller's)
        ret, tail = "std::string", "return %s.take_text(0);"
        returns = "the %s text %s" % ("JSON" if one.get("text") != "utf8" else "UTF-8", one["name"])
    elif (one is not None and one["kind"] in ("array", "data") and not one.get("list") and not one.get("per_item")
          and not one.get("sparse")):
        # (lane last-g1: a "per_item" output, resample's `resampled`, is a LIST the core answers nested, or with
        # "one_item_itself" the one array itself: Outputs below, read by name; take(0) read a list's first entry only)
        ret, tail = "AnyArray", "return %s.take(0);"
        returns = "the array %s (%s %s)%s" % (one["name"], one.get("dtype"), one.get("shape"), written)
    elif not outputs:
        ret, tail = "void", "(void)%s;"
        returns = "nothing"
    else:
        ret, tail = "Outputs", "return %s;"
        sizes = set(f.get("sizes_outputs") or [])
        returns = "the outputs by name: %s" % ", ".join(
            "%s (%s%s%s%s)" % (o["name"], o["kind"], ", when given" if o.get("conditional") else "",
                               ", nested: Outputs::nested" if o.get("nested") else "",
                               "; one unnamed array given: the array itself" if o.get("one_item_itself") else "")
            for o in outputs if o["name"] not in sizes)
    if mode == "array" and not dst_params:
        # thin2-g1 (thin-g1 audit doubt): the TREE overload, which the array overload calls for a non-numeric array, is
        # declared HERE at namespace scope (inline, no default arguments: its definition just below adds them), so the
        # call needs no block-scope function declaration (an inline function cannot be declared at block scope)
        out.append("inline %s %s(const Value &, %sconst Keywords &);" % (ret, name,
                                                                         "const %s &, " % struct if struct else ""))
    out.append("/// %s" % comment(f["doc"]))
    out.append("/// Python: %s. Returns %s.%s" % (python_signature(f), returns, renamed_note(f["name"], name)))
    # (lane w846) the arrays' and the outputs' own texts, as a method's (`method_forms_doc`)
    for title, values in (("Arrays", f["arrays"]), ("Outputs", f["outputs"])):
        texts = ["/// - %s: %s" % (x["name"], comment(x["doc"])) for x in values if x.get("doc")]
        out += (["/// %s:" % title] + texts) if texts else []
    written = [a for a in order if arrays[a].get("inplace")]
    if written:
        # lane w620c (function_reason): a required in-place array is the caller's own, written by the core
        out.append("/// %s: written IN PLACE by the core (pass your own writable arrays: each InOut views it)." %
                   ", ".join(written))
    head = "inline %s %s(%s) {" % (ret, name, ", ".join(params))
    # (lane behind-c-a, E4: no `follows` argument: mojolearn_function_call_form answers an output whose dtype follows
    # an input array's in it, matmul's product; lane w630a: no `by_key` argument, genfix4 G4-1's one RESULT field per
    # key, deleted with read_h5ad's `elements`)
    forms = function_forms_cpp(f)
    words = ""
    if forms:
        # lane forms-a (plan.container_of): outputs in a container (Entry::items / rows) or cut by their lengths
        # (Entry::parts), presented once per call (FunctionTable::apply_forms)
        words = ", {%s}" % ", ".join(forms)
    body = ["static const detail::FunctionTable table(%s%s);" % (cstr(f["path"]), words)]  # (found once per process)
    if mode == "array" and not dst_params:
        # thin-g1 audit: only a float32 / float64 / int32 / int64 array is the source's own array path (Python's, the
        # Rust and Go runtimes'); any other array (a bool one) is ONE ARRAY node of a TREE, as it was before the lane
        # (lane w669, task L2 (B): a TEXT array, a std::vector<std::string> given as the Input, is the source's own
        # path too: the core's text digest, the same as Python's digest of the list)
        src = argname[filled[0]]
        body.append("if (%s.dtype() != MOJOLEARN_DTYPE_F32 && %s.dtype() != MOJOLEARN_DTYPE_F64 && "
                    "%s.dtype() != MOJOLEARN_DTYPE_I32 && %s.dtype() != MOJOLEARN_DTYPE_I64 && "
                    "%s.dtype() != MOJOLEARN_DTYPE_TEXT) {" % ((src,) * 5))
        # (the TREE overload: declared above the array overload, defined just below it)
        body.append("    return %s(Value::array_item(%s)%s, keywords);" % (name, src, ", params" if struct else ""))
        body.append("}")
    if mode == "tree":
        # ONE TREE of the value (held for the call: the pack borrows its node words), its arrays the items list
        body.append("const Value tree_ = Value::tree_of(%s);" % tree_arg)
    values = "detail::with(%s, keywords)" % ("params.pack()" if struct else "detail::Pack()")
    if mode == "tree" or answers is not None:
        # (read again after the pack is made: the tree's value added to it, or an object's rules over the values given)
        body.append("%sdetail::Pack values = %s;" % ("" if mode == "tree" else "const ", values))
        values = "values"
    if mode == "tree":
        body.append("values.add(%s, tree_);" % cstr(filled[1]))
    if answers is not None:
        body.append("static const detail::ObjectRow row%s;" % object_row(answers))
    if order and listed:
        # one key and view per item, in order (detail::ArrayList: an unnamed item, an absent one)
        call = "table.run_lists(detail::ArrayList()%s, %s%s)" % ("".join(".%s(%s, %s)" % (
            "named" if arrays[a].get("named") else "list" if arrays[a].get("list") else "one", cstr(a), argname[a])
            for a in order), values, given)
    else:
        call = "table.run({%s}, {%s}, %s%s)" % (", ".join(cstr(a) for a in order), ", ".join(argname[a] for a in order),
                                               values, given)
    body.append(tail % call)
    # a wrapper that is its table and one call is one line; one with more to do keeps a statement a line
    out += (["%s %s }" % (head, " ".join(body))] if len(body) == 2 else
            [head] + ["    " + statement for statement in body] + ["}"])
    out += record_overload(f, name, ret, order, arrays, argname, params, filled, listed)
    if mode is None:
        # the forms test's typed call (forms_typed_cpp): the wrapper's scope and name, its arrays in their positional
        # order (a list or named one by its kind) and its params struct
        TYPED_FORMS["functions"][f["path"]] = {
            "scope": scope, "name": name, "struct": struct,
            "order": [(a, "named" if arrays[a].get("named") else "list" if arrays[a].get("list")
                       else "inout" if arrays[a].get("inplace") else "plain")  # lane w682a: a writable InOut
                      for a in order],
            # lane w656 (T9): the wrapper's return type, formals and value fields, for a frozen distribution's methods
            # (`frozen_lines`)
            "ret": ret, "formals": list(params),
            "fields": [field_name(p["name"], False) for p in value_params]}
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
            "inline %s %s(%s) { %s%s; }" % (ret, name, ", ".join(formals), "" if ret == "void" else "return ", call)]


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
            "#include <utility>", "#include <vector>", "", '#include "mojolearn.hpp"',
            # audit w632a: the classes a function that answers ONE new state returns (read_h5ad's SingleCellData)
            '#include "estimators.hpp"'] + (['#include "objects.hpp"'] if plan.objects(offered) else []) + ["",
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
    OBJECT_ANSWERS.clear()
    OBJECT_ANSWERS.update(plan.object_answers(offered))
    before = len(out)  # (where the objects go: ahead of the functions, whose wrappers answer some)
    bodies = plan.method_bodies(offered)  # (their class finds them by their path itself: no wrapper, no params struct)
    opened = []  # the namespaces the functions of one module, one after another, stand in
    for f in offered:
        if f["path"] in bodies:
            continue
        # lane FIX-TEMPLATES: a function C++ cannot name or map is LEFT with its reason (its conformance entry a skip),
        # never a raise
        try:
            path, scope, names = module_scope(f["module"], "function %s" % f["path"], top, scopes)
            body = function_lines(f, names, scope)
        except (Refused, KeyError) as why:
            if left_functions is not None:
                left_functions.add(f["path"])
            out += close_namespaces(opened) + ["", "// LEFT: %s: %s" % (f["path"], comment(why))]
            opened = []
            continue
        if path != opened:
            out += close_namespaces(opened) + [""] + open_namespaces(path)
            opened = path
        out += [""] + body
        if f["path"] == "check" and not f.get("module"):
            # genfix3 G3-3: the check of a RESULT OBJECT (Python's OptimizeResult ... .check()): estimator None and the
            # result object's class name; the core's report says why nothing is compared, in its words
            claim("namespace mojolearn", top, "check_result_object", "the check of a result object")
            out += ["", "/// The check of a result object of class `result_class` (Python's result.check()): nothing is "
                        "compared; the core's report says why, in its words.",
                    "inline std::string check_result_object(const std::string &result_class) {",
                    "    check_params params_;", "    params_.estimator = Value();",
                    "    params_.result_class = Value(result_class);", "    return check(Input(), {}, params_);", "}"]
    out += close_namespaces(opened)
    made = [f for f in offered if f["path"] in TYPED_FORMS["functions"] or f["path"] in bodies]
    for module, (_holds, fs) in plan.frozen_modules(made).items():
        try:
            out += frozen_lines(module, fs, top, scopes)
        except (Refused, KeyError) as why:
            out += ["", "// LEFT: the frozen form of %s: %s" % (module, comment(why))]
    for module, law in plan.frozen_laws(made).items():
        try:
            out += frozen_law_lines(module, law, made, top, scopes)
        except (Refused, KeyError) as why:
            out += ["", "// LEFT: %s of %s's frozen form: %s" % (law["object"]["name"], module, comment(why))]
    # (a method that answers an object of another class, StateSpace::to_tf a TransferFunction: lanes w809 and w813 each
    # wrote it; lane w823's merge keeps lane w809's form, `object_lines`' `later`, which the join's forms tests read)
    objects, later = [], []
    for o in [o for o in plan.objects(made) if not o["same_name"]]:
        try:
            objects += object_lines(o, top, scopes, later)
        except (Refused, KeyError) as why:
            objects += ["", "// LEFT: the object %s.%s: %s" % (o["module"], o["name"], comment(why))]
    out[before:before] = objects + later
    out += verify_hpp(plans["verify"], top)
    out += ["", "} // namespace mojolearn", "", "#endif // MOJOLEARN_CPP_FUNCTIONS_HPP"]
    return no_unused_parameters(OUT_FUNCTIONS, "\n".join(out) + "\n")


#: lane w885: the modules' first words a Session has functions of, "" the top-level functions (set by estimators_hpp)
SESSION_ROOTS = []


def session_class(module):
    """The class of module `module`'s (its path's words) functions on a session's tensors, in session_functions."""
    return "_".join([cpp_name(part, "module") for part in module] or ["top"]) + "_functions"


SESSION_HEAD = r'''
/// What a call in a session is given: a tensor of the session (its std::int64_t, as every method of Session answers and
/// takes one, or the answer of a call that answered one), an estimator of the session, a sparse matrix of its tensors
/// (Value::sparse_tensor), an array of the caller's (anything an Input is made from: viewed for the call), a number, a text
/// or any other Value, or an object that a function takes as an array (optimize::BFGS).
class SessionArray {
public:
    SessionArray() = default;  ///< An array not given.
    SessionArray(std::int64_t tensor) : value_(Value::tensor(tensor)) {}
    SessionArray(const SessionAnswer &answer) : value_(Value::tensor(answer)) {}
    SessionArray(const SessionEstimator &model);
    template <class T, std::enable_if_t<std::is_base_of_v<detail::HeldFit, T>, int> = 0>
    SessionArray(const T &object) : value_(Value::map({{"@held", Value::array_item(object)}})) {}
    template <class T, std::enable_if_t<!std::is_base_of_v<detail::HeldFit, T> && !std::is_same_v<T, std::int64_t> &&
                                            !std::is_same_v<T, SessionAnswer> && !std::is_same_v<T, SessionArray> &&
                                            std::is_constructible_v<Value, const T &>, int> = 0>
    SessionArray(const T &value) : value_(value) {}
    template <class T, std::enable_if_t<!std::is_base_of_v<detail::HeldFit, T> && !std::is_same_v<T, SessionAnswer> &&
                                            !std::is_same_v<T, SessionArray> && !std::is_constructible_v<Value, const T &> &&
                                            std::is_constructible_v<Input, const T &>, long> = 0>
    SessionArray(const T &array) : value_(Value::array_item(Input(array))) {}

    const Value &value() const noexcept { return value_; }

private:
    Value value_;
};

namespace detail {

/// One argument of a call by position, or the ones by name (Keywords).
inline void session_take(std::vector<Value> &positional, Keywords &, const SessionArray &given) {
    positional.push_back(given.value());
}
inline void session_take(std::vector<Value> &, Keywords &named, const Keywords &given) {
    for (const auto &item : given.items()) named.set(item.first, item.second);  // small-loop(the call's keywords)
}

/// The functions of one module on the tensors of one session, which must outlive this.
class SessionFunctions {
public:
    explicit SessionFunctions(Session &session) noexcept : session_(&session) {}

    /// The call of what `path` names, as its reference writes it: `args` by position, Keywords among them those by name.
    /// `s.functions().call_at("fft.rfft", x, 8)` is s.fft.rfft(x, 8). What a class's method runs has no member here, and
    /// this reaches it on tensors: `call_at("spatial.transform.rotation_as_matrix", quat)`.
    template <class... Args>
    SessionAnswer call_at(const char *path, const Args &...args) const {
        std::vector<Value> positional;
        Keywords named;
        (session_take(positional, named, args), ...);
        return session_->@FUNCTION@(path, positional.empty() ? Value() : Value::list(positional),
                                    named.empty() ? Value() : Value::map(named.items()));
    }

protected:
    using Arrays = std::vector<std::pair<std::string, Value>>;

    /// The call of the function at `path`: its arrays by name (an array not given is None), its values, any other keyword.
    /// (The names end in "_": a module's own functions have the others.)
    SessionAnswer call_(const char *path, Arrays named, const Keywords &values, const Keywords &keywords) const {
        for (const Keywords *given : {&values, &keywords}) {
            for (const auto &item : given->items()) named.push_back(item);  // small-loop(the values given)
        }
        return session_->@FUNCTION@(path, Value(), Value::map(named));
    }

    static Value list_(const std::vector<SessionArray> &items) {
        std::vector<Value> values;
        for (const SessionArray &item : items) values.push_back(item.value());  // small-loop(a list argument's arrays)
        return values.empty() ? Value() : Value::list(values);
    }

    static Value map_(const std::vector<std::pair<std::string, SessionArray>> &items) {
        Arrays values;
        for (const auto &item : items) values.emplace_back(item.first, item.second.value());  // small-loop(as above)
        return values.empty() ? Value() : Value::map(values);
    }

    Session *session_;
};

} // namespace detail

/// An estimator of a session, which must outlive this: `auto pca = s.make<mojolearn::PCA>(params);
/// auto z = pca.fit(x).transform(x);`. Its methods take what the class's take, in the reference's order, with a tensor of
/// the session (or any SessionArray) in each place and Keywords last for what is given by name, and answer tensors: each
/// call is a node of the session. Its state is a value of the session too, so a saved program carries it. The core binds
/// the arguments, and refuses what the class does not have in its own words.
class SessionEstimator {
public:
    /// The estimator that is tensor `k` of `answer`, a call made in `session` (SessionAnswer::classes names its class).
    SessionEstimator(Session &session, const SessionAnswer &answer, std::size_t k = 0)
        : session_(&session), class_(answer.classes.at(k)), tensor_(answer.tensors.at(k)) {}

    /// The class's name, and the tensor of the session that is the estimator now.
    const std::string &class_name() const noexcept { return class_; }
    std::int64_t tensor() const noexcept { return tensor_; }
    /// The estimator as a setting of another (`params.estimator = ridge;`, a pair of a Pipeline's `steps`): it goes
    /// there as it is, its fit with it.
    operator Value() const { return Value::tensor(tensor_); }

    /// The call of member `name` of the class: `args` its arguments by position, Keywords among them those by name.
    template <class... Args>
    SessionAnswer call(const char *name, const Args &...args) {
        std::vector<Value> positional{Value::tensor(tensor_)};
        Keywords named;
        (detail::session_take(positional, named, args), ...);
        SessionAnswer answer = session_->@FUNCTION@((class_ + "." + name).c_str(), Value::list(positional),
                                                    named.empty() ? Value() : Value::map(named.items()));
        if (answer.state) tensor_ = *answer.state;
        return answer;
    }
    /// A fitted attribute, by its name. An answer of texts (feature_names_in_, get_feature_names_out, the labels of a fit on
    /// texts) is a tensor whose name ends in ".@texts": the session's function_value of it answers them.
    SessionAnswer attribute(const char *name) { return call(name); }
    /// A fitted attribute that is an estimator (`search.model("best_estimator_")`), or item k of one that is a list.
    SessionEstimator model(const char *name, std::size_t k = 0) { return SessionEstimator(*session_, call(name), k); }

    // The methods of the library's classes, by their references' names: which of them this class has, the core says.
@METHODS@
private:
    Session *session_;
    std::string class_;
    std::int64_t tensor_;
};

inline SessionArray::SessionArray(const SessionEstimator &model) : value_(Value::tensor(model.tensor())) {}

template <class E> SessionEstimator @SESSION@::make(const typename E::Params &params, const Keywords &keywords) {
    Keywords given = params.template pack<Keywords>();
    for (const auto &item : keywords.items()) given.set(item.first, item.second);  // small-loop(the settings by name)
    return SessionEstimator(*this, @FUNCTION@(E::python_class, Value(), Value::map(given.items())));
}
'''

#: the members of the runtime's SessionEstimator a method's name must not take (such a method is `call`ed by its name)
SESSION_ESTIMATOR_OWN = {"class_name", "tensor", "call", "attribute", "model"}


def session_methods(plans, session):
    """lane w897: the members of SessionEstimator: one a method name of the classes a session makes, each the one call of
    that name; a method that answers the estimator itself in most of the classes that have it (fit) answers it here, and
    `call(name, ..)` answers what any other class's gives."""
    found = {}
    for e in plans["estimators"]:
        for m in e["methods"]:
            if e is session or m.get("protocol") is not None or m["hidden"] or e["constructs"]:
                continue
            own = m["output_form"] == "self" or [o["kind"] for o in m["outputs"]] == ["self"]
            try:
                found.setdefault(m["public"], (method_name(m), []))[1].append(own)
            except Refused:
                continue  # (a name C++ cannot hold: `call`ed by its name)
    out, taken = [], set(SESSION_ESTIMATOR_OWN)
    for public, (name, own) in sorted(found.items()):
        if name in taken:
            continue
        taken.add(name)
        out.append("    template <class... Args> %s %s(const Args &...args) { %s; }" % (
            ("SessionEstimator &", name, "call(%s, args...); return *this" % cstr(public)) if 2 * sum(own) > len(own) else
            ("SessionAnswer", name, "return call(%s, args...)" % cstr(public))))
    return "\n".join(out)


def session_functions_hpp(plans):
    """lane w885: THE FUNCTIONS ON A SESSION'S TENSORS (cpp/include/mojolearn/session_functions.hpp): one class a module,
    one member a function, `s.signal().find_peaks(power, params)`, with the arrays in the order the function's own wrapper
    takes them (TYPED_FORMS, which functions_hpp fills) and its own params struct. No function is written here again: a
    member hands its values to Session's one call, and the core binds them."""
    plans = _plans_of(plans)
    by_path = {f["path"]: f for f in plans["functions"]}
    cls = next((e for e in plans["estimators"] if any(m["calls_functions"] for m in e["methods"])), None)
    if cls is None:
        return None
    method = next(m for m in cls["methods"] if m["calls_functions"])
    modules = {(root,) if root else (): [] for root in SESSION_ROOTS}
    for path, r in TYPED_FORMS["functions"].items():
        f = by_path[path]
        if not plan.in_session(f):
            continue
        parts = tuple(path.split(".")[:-1])
        for k in range(len(parts) + 1):
            modules.setdefault(parts[:k], [])
        modules[parts].append((f, r))
    out = ["// SPDX-License-Identifier: Apache-2.0", HEAD,
           "// The library on the tensors of a Session, by its references' names: `s.fft().rfft(x)`,",
           "// `s.make<mojolearn::PCA>().fit(x)`. Each takes what the function or class of its name takes and answers tensors.",
           "#ifndef MOJOLEARN_CPP_SESSION_FUNCTIONS_HPP", "#define MOJOLEARN_CPP_SESSION_FUNCTIONS_HPP", "",
           "#include <cstdint>", "#include <string>", "#include <type_traits>", "#include <utility>", "#include <vector>", "",
           '#include "functions.hpp"', '#include "objects.hpp"', "", "namespace mojolearn {"]
    owner = cpp_name(cls["name"], "estimator")
    head = "\n".join(out) + "\n" + SESSION_HEAD.replace("@FUNCTION@", method_name(method)).replace(
        "@SESSION@", owner).replace("@METHODS@", session_methods(plans, cls))
    out = ["namespace session_functions {", ""]
    for module in sorted(modules, key=lambda m: (-len(m), m)):  # (a module before the one that answers it)
        name = session_class(module)
        shown = "::".join(("mojolearn",) + module)
        out += ["/// The functions of %s on a session's tensors." % shown,
                "class %s : public detail::SessionFunctions {" % name, "public:",
                "    using detail::SessionFunctions::SessionFunctions;"]
        for child in sorted(m for m in modules if len(m) == len(module) + 1 and m[:-1] == module) if module else ():
            out.append("    /// The functions of %s." % "::".join(("mojolearn",) + child))
            out.append("    %s %s() const { return %s(*session_); }" % (
                session_class(child), cpp_name(child[-1], "module"), session_class(child)))
        for f, r in modules[module]:
            arrays = {a["name"]: a for a in f["arrays"]}
            taken, formals, given, optional = {"params": 1, "keywords": 1, r["name"]: 1}, [], [], False
            for a, kind in r["order"]:
                arg = free_argument(cpp_name(a, "array"), taken)
                taken[arg] = 1
                optional = optional or bool(arrays[a].get("optional"))
                kind_text = {"list": "const std::vector<SessionArray> &",
                             "named": "const std::vector<std::pair<std::string, SessionArray>> &"}.get(
                                 kind, "const SessionArray &")
                formals.append("%s%s%s" % (kind_text, arg, (" = {}" if optional else "")))
                given.append("{%s, %s}" % (cstr(a), "list_(%s)" % arg if kind == "list" else "map_(%s)" % arg
                                           if kind == "named" else "%s.value()" % arg))
            values = "Keywords()"
            if r["struct"]:
                struct = "::%s::%s" % (r["scope"], r["struct"])
                formals.append("const %s &params = %s()" % (struct, struct))
                values = "params.pack<Keywords>()"
            formals.append("const Keywords &keywords = Keywords()")
            out.append("    SessionAnswer %s(%s) const { return call_(%s, {%s}, %s, keywords); }  ///< As ::%s::%s." % (
                r["name"], ", ".join(formals), cstr(f["path"]), ", ".join(given), values, r["scope"], r["name"]))
        out += ["};", ""]
    out += ["} // namespace session_functions", ""]
    for root in SESSION_ROOTS:
        word = cpp_name(root, "module") if root else "functions"
        name = session_class((root,) if root else ())
        out.append("inline session_functions::%s %s::%s() { return session_functions::%s(*this); }" % (
            name, owner, word, name))
    out += ["", "} // namespace mojolearn", "", "#endif // MOJOLEARN_CPP_SESSION_FUNCTIONS_HPP"]
    # (the generated members checked, not the fixed head: a constructor's argument is read in its initializers)
    return head + no_unused_parameters(OUT_SESSION, "\n".join(out) + "\n")


def frozen_law_lines(module, law, functions, top, scopes):
    """lane w805 (plan.frozen_laws): `stats::make_distribution(stats::gamma::frozen(a))`, SciPy's
    make_distribution(stats.gamma): an overload of the function that takes a distribution by its name, for one frozen form:
    one call of it with that name and the held arrays, shift, scale and device."""
    fs = plan.frozen_modules(functions)[module][1]
    held = TYPED_FORMS["functions"][fs[0]["path"]]
    rec = TYPED_FORMS["functions"][law["object"]["fit"]["path"]]
    path, _scope, _names = module_scope(law["object"]["module"], "%s of %s" % (rec["name"], module), top, scopes)
    source = {target: n for n, target in law["names"]}
    member = {a: "dist.%s_" % formal.split("=")[0].split("&")[-1].strip()
              for (a, _kind), formal in zip(held["order"], held["formals"])}
    call = [member[source[a]] if a in source else "Input()" for a, _kind in rec["order"]]
    body = ["%s params;" % rec["struct"], "params.%s = %s;" % (field_name(law["text"], False), cstr(law["name"]))]
    body += ["params.%s = dist.params_.%s;" % (fd, fd) for fd in held["fields"] if fd in rec["fields"]]
    body.append("return %s(%s);" % (rec["name"], ", ".join(call + ["params"])))
    return [""] + open_namespaces(path) + [
        "", "/// %s of the frozen %s: the distribution with its parameters, shift and scale. The arrays are read by this "
        "call alone." % (rec["name"], module),
        "inline %s %s(const ::%s::frozen &dist) { %s }" % (rec["ret"], rec["name"], held["scope"], " ".join(body)),
        ""] + close_namespaces(path)


def frozen_lines(module, fs, top, scopes):
    """lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4; plan.frozen_modules): scipy.stats' frozen distribution as a C++
    value in the module's namespace: `const mojolearn::stats::norm::frozen d(loc, scale);` then `d.cdf(x)`. It holds
    the arrays the module's wrappers take after their first one (their formals and defaults: `stats::t::frozen d(df)`)
    and the first wrapper's params struct (`cdf_params`, whose fields every wrapper of the module has); each method is
    the wrapper of that name called with them (the held fields copied into its own params struct): the same call, so
    the same answer, bit for bit. Nothing is checked or computed here. Lane w705b: a method takes its own arrays (none:
    `d.mean()`; expect's lb and ub optional) and, when it has values of its own, its wrapper's params struct
    (`rvs_params`), whose held fields are set to the held ones."""
    path, scope, names = module_scope(module, "the frozen form of %s" % module, top, scopes)
    claim(scope, names, "frozen", "the frozen form of %s" % module)
    first = TYPED_FORMS["functions"][fs[0]["path"]]
    holds = plan.frozen_modules(fs)[module][0]

    def arg_of(formal):
        return formal.split("=")[0].split("&")[-1].strip()

    def arrays_of(rec):
        # (array name, formal) of the wrapper's arrays, in its order
        return [(a, formal) for (a, _kind), formal in zip(rec["order"], rec["formals"])]
    held = [formal for a, formal in arrays_of(first) if a in holds]
    args = [arg_of(x) for x in held]
    for f in fs:
        rec = TYPED_FORMS["functions"][f["path"]]
        if ([arg_of(x) for a, x in arrays_of(rec) if a in holds] != args
                or not set(first["fields"]) <= set(rec["fields"]) or bool(rec["struct"]) != bool(first["struct"])):
            raise Refused("cpp_template: %s's wrappers do not take the same held arguments" % module)
    struct = first["struct"]
    ctor = held + (["const %s &params = %s()" % (struct, struct)] if struct else [])
    inits = ["%s_(%s)" % (a, a) for a in args] + (["params_(params)"] if struct else [])
    out = ["", ] + open_namespaces(path) + ["",
           "/// The frozen form of %s (scipy.stats' frozen distribution): it holds the arrays %s%s, and each method is "
           "the function of that name called with them (the same call, so the same answer, bit for bit). The arrays "
           "are held as views, as every Input is (never copied): they must outlive the object." % (
               module, ", ".join(args) or "(none)", " and the named values (a %s)" % struct if struct else ""),
           "struct frozen {"]
    out += ["    Input %s_;  ///< the held array %s" % (a, a) for a in args]
    if struct:
        out.append("    %s params_;  ///< the held named values (every method's params struct has these fields)" % struct)
    out += ["    /// Freezes %s: the arrays as the functions take them after their first, then the named values." % module,
            "    explicit frozen(%s)%s {}" % (", ".join(ctor), (" : " + ", ".join(inits)) if inits else "")]
    for f in fs:
        rec = TYPED_FORMS["functions"][f["path"]]
        target = "::%s::%s" % (rec["scope"], rec["name"])
        own = [formal for a, formal in arrays_of(rec) if a not in holds]
        call_args = ["%s_" % arg_of(x) if a in holds else arg_of(x) for a, x in arrays_of(rec)]
        own_fields = [fd for fd in rec["fields"] if fd not in first["fields"]]
        body = []
        if struct and rec["struct"] == struct:
            call_args.append("params_")
        elif struct:
            if own_fields:
                own = own + ["%s params = %s()" % (rec["struct"], rec["struct"])]
            else:
                body.append("        %s params;" % rec["struct"])
            body += ["        params.%s = params_.%s;" % (fd, fd) for fd in first["fields"]]
            call_args.append("params")
        body.append("        return %s(%s);" % (target, ", ".join(call_args)))
        out += ["    /// %s with the held arguments%s." % (f["path"], ": its own are the array%s %s%s" % (
                    "s" if len(own) - bool(own_fields) > 1 else "", ", ".join(
                        arg_of(x) for x in own[:len(own) - bool(own_fields)]) or "(none)",
                    " and the fields %s of its params struct" % ", ".join(own_fields) if own_fields else "")
                    if own else ""),
                "    %s %s(%s) const {" % (rec["ret"], rec["name"], ", ".join(own))] + body + ["    }"]
    return trail_docs(fold_bodies(out, _FOLD_ROWS)) + ["};", ""] + close_namespaces(path)


#: lane w779: {path: its object row} of the functions that answer an object (plan.object_answers), set by functions_hpp
OBJECT_ANSWERS = {}


def name_words(items):
    """An ObjectNames of these names."""
    return "{%s}" % ", ".join(cstr(n) for n in items)


def rule_words(items):
    """The ObjectRules of a row or a method."""
    return "{%s}" % ", ".join("{%s, Value(%s), %s, %s}" % (
        cstr(r["param"]), ("true" if r["value"] else "false") if isinstance(r["value"], bool) else
        "std::int64_t{%d}" % r["value"] if isinstance(r["value"], int) else cstr(r["value"]),
        cstr(r["when"][0] if r["when"] else ""), cstr(r["when"][1] if r["when"] else "")) for r in items)


def taken_words(f, taken):
    """The arrays and the values of function `f` among `taken`, in its signature's order: two ObjectNames."""
    arrays = {a["name"] for a in f["arrays"]}
    order = [s["name"] for s in f["signature"] if s["name"] in taken]
    return name_words([n for n in order if n in arrays]), name_words([n for n in order if n not in arrays])


def object_row(o):
    """An object's detail::ObjectRow."""
    fit = taken_words(o["fit"], set(o["fit_takes"])) if o["fit"] else ("{}", "{}")
    values = [s["name"] for s in o["signature"] if not plan.object_spec(o, s["name"])[0]]
    return "{%s, %s, %s, %s, %s, %s, %s, %s}" % (
        cstr("%s.%s" % (o["module"], o["name"])), fit[0], fit[1], name_words([k for k, _ in o["keeps"]]),
        name_words([k for k, value in o["keeps"] if value]), name_words(values), name_words(o["holds"]),
        rule_words(o["defaults"]))


#: an operator's method's forms (lane w813; gen_function_schema.py `attach_objects` "operators")
OBJECT_NUMBER = "Input(&%s, std::initializer_list<std::int64_t>{})"


def object_operator_lines(o, cls):
    """lane w813: the operators of an object that has them (StateSpace), each the method the schema names."""
    out = []
    for symbol, forms in sorted((o["kind"].get("operators") or {}).items()):
        def method(form):
            return cpp_name(forms[form], "method")
        if forms.get("object"):
            m = next(m for m in o["kind"]["methods"] if m["name"] == forms["object"])
            source = {to: name for name, to in o["kind"]["operand"].items()}
            out += ["    %s operator%s(const %s &other) const {" % (cls, symbol, cls), "        return %s(%s);" % (
                method("object"), ", ".join("other.lent(%s)" % cstr(source[a["argument"]]) for a in m["own"])), "    }"]
        if forms.get("value"):
            out += ["    %s operator%s(const Input &value) const { return %s(value); }" % (cls, symbol, method("value")),
                    "    %s operator%s(double value) const { return %s(%s); }" % (
                        cls, symbol, method("value"), OBJECT_NUMBER % "value")]
        if forms.get("reflected"):
            out += ["    friend %s operator%s(const Input &value, const %s &object) { return object.%s(value); }" % (
                        cls, symbol, cls, method("reflected")),
                    "    friend %s operator%s(double value, const %s &object) { return object.%s(%s); }" % (
                        cls, symbol, cls, method("reflected"), OBJECT_NUMBER % "value")]
        if forms.get("alone"):
            out.append("    %s operator%s() const { return %s(); }" % (cls, symbol, method("alone")))
    return ["    // the reference's operators, each the method of its name above"] + out if out else []


def object_lines(o, top, scopes, later=None):
    """lane w779 (plan.objects): an object that holds a fit (scipy.interpolate's classes) as a C++ class in its functions'
    namespace: `interpolate::CubicSpline s(x, y, {{"bc_type", "natural"}}); s(t); s.derivative({{"nu", 2}})`, over
    objects.hpp `detail::HeldFit`. Its arrays are the constructor's parameters in the reference's order, everything else
    goes by the reference's names, as a method's keywords do. An object that makes another (CubicSpline a PPoly) derives from
    it. A row with its fit's own name (make_interp_spline) has no class: the function's wrapper answers the object
    (`answered`). A method that answers an object of another class (lane w809: StateSpace's to_tf, a solver's dense_output)
    is declared here and defined in `later`, which the caller writes behind every class, for the two can answer each
    other."""
    what = "the object %s.%s" % (o["module"], o["name"])
    path, scope, names = module_scope(o["module"], what, top, scopes)
    cls = cpp_name(o["name"], "object")
    claim(scope, names, cls, what)
    base = cpp_name(o["makes"], "object") if o["makes"] != o["name"] else "detail::HeldFit"
    specs = {s["name"]: plan.object_spec(o, s["name"]) for s in o["signature"]}
    values = [s["name"] for s in o["signature"] if not specs[s["name"]][0]]
    formals, lays = [], []
    for s in sorted((s for s in o["signature"] if specs[s["name"]][0]), key=lambda s: specs[s["name"]][1]["optional"]):
        spec, arg = specs[s["name"]][1], cpp_name(s["name"], "argument")
        if spec.get("list"):
            formals.append("const std::vector<Input> &%s" % arg)
            lays.append("        for (const Input &item : %s) arrays.emplace_back(%s, item);" % (arg, cstr(s["name"])))
        else:
            # (an optional array comes after every required one: C++ takes them by position)
            formals.append("const Input &%s%s" % (arg, " = Input()" if spec["optional"] else ""))
            lays.append("        %sarrays.emplace_back(%s, %s);" % (
                "if (%s.present()) " % arg if spec["optional"] else "", cstr(s["name"]), arg))
    others = sorted({cpp_name(m["answers"], "object") for m in o["kind"]["methods"] if m["answers"] not in (None, o["name"])}
                    if o["makes"] == o["name"] else ())
    behind = []
    out = [""] + open_namespaces(path) + ["", *("class %s;" % other for other in others), "/// %s" % comment(o["doc"]),
           "class %s : public %s {" % (cls, base), "public:",
           "    /// Holds the arrays as views (they must outlive the object) and, by name, %s%s." % (
               ", ".join(values), "; calls the fit once" if o["fit"] else ""),
           "    explicit %s(%s)%s {" % (cls, ", ".join(formals + ["const Keywords &params = Keywords()"]),
                                       "" if base == "detail::HeldFit" else " : %s(detail::Unmade())" % base),
           "        static const detail::ObjectRow row%s;" % object_row(o),
           "        Arrays arrays;"] + lays + ["        take(row, arrays, params);"]
    if o["fit"]:
        out += ["        static const detail::FunctionTable table(%s);" % cstr(o["fit"]["path"]),  # (found once per process)
                "        fit(row, table, arrays);"]
    out.append("    }")
    if o["makes"] == o["name"]:
        for m in o["kind"]["methods"]:
            f = m["function"]
            own_values = [a for a in m["own"] if not a["array"]]
            own_arrays = [a for a in m["own"] if a["array"]]
            got = taken_words(f, set(m["held"]) | {a["argument"] for a in m["own"]})
            keeps = name_words([k for k, _ in m["keeps"]]), name_words([k for k, value in m["keeps"] if value])
            one = len([x for x in f["outputs"]]) == 1
            ret = cpp_name(m["answers"], "object") if m["answers"] else ("AnyArray" if one else "Outputs")
            name = "operator()" if m["name"] == "__call__" else cpp_name(m["name"], "method")
            several = {a["name"] for a in f["arrays"] if a.get("or_array")}  # (one array, or its coordinates)
            heads = ["const %s &%s" % ("Points" if a["argument"] in several else "Input", cpp_name(a["name"], "argument"))
                     for a in own_arrays]
            given = "{%s}" % ", ".join("{%s, %s}" % (cstr(a["argument"]), cpp_name(a["name"], "argument"))
                                       for a in own_arrays if a["argument"] not in several)
            lent = ["        for (const Input &item : %s) own.emplace_back(%s, item);" % (
                cpp_name(a["name"], "argument"), cstr(a["argument"])) for a in own_arrays if a["argument"] in several]
            if lent:
                lent.insert(0, "        Arrays own%s;" % given)
                given = None
            if own_values:
                heads.append("const Keywords &params = Keywords()")
            out += ["    /// %s. With what the object holds%s%s." % (
                        comment(plan.body_doc(f["doc"])).rstrip("."), ", its own %s by name" % ", ".join(a["name"] for a in own_values) if own_values else "",
                        ": the changed object, this one stays as it is" if m["in_place"] else "")]
            other = m["answers"] not in (None, o["name"])
            if other:  # (its body stands behind the other class)
                out.append("    %s %s(%s) const;" % (ret, name, ", ".join(heads)))
                into = [""] + open_namespaces(path) + ["", "inline %s %s::%s(%s) const {" % (
                    ret, cls, name, ", ".join(h.split(" = ")[0] for h in heads))]
            else:
                into = ["    %s %s(%s) const {" % (ret, name, ", ".join(heads))]
            into += [
                    "        static const detail::ObjectMethod method{%s, %s, %s, {%s}, %s, %s, %s, %s, %s};" % (
                        cstr("%s.%s" % (o["name"], m["name"])), got[0], got[1], ", ".join("{%s, %s, %s}" % (
                            cstr(a["name"]), cstr(a["argument"]), "true" if a["held"] else "false") for a in own_values),
                        keeps[0], keeps[1], rule_words(m["sets"]),
                        name_words([a["argument"] for a in m["own"] if a["replaces"]]), name_words(m["drops"])),
                    "        static const detail::FunctionTable table(%s);" % cstr(f["path"])]  # (found once per process)
            into += lent
            given = "method, table, %s, %s" % ("own" if given is None else "Arrays" + given,
                                               "params" if own_values else "Keywords()")
            if other:
                into += ["        return %s::made_from(*this, %s);" % (ret, given), "}", ""] + close_namespaces(path)
                behind += into
                continue
            if m["answers"]:
                into += ["        %s made(*this);" % ret, "        made.become(%s);" % given, "        return made;"]
            else:
                into.append("        return call(%s)%s;" % (given, ".take(0)" if one else ""))
            out += into + ["    }"]
        if any(a["makes"] == o["name"] and a["module"] == o["module"] for a in OBJECT_ANSWERS.values()):
            out += ["    /// (The functions that answer one: the object of their outputs and the values given.)",
                    "    static %s answered(const detail::ObjectRow &row, const detail::Pack &given, Outputs answer) {" % cls,
                    "        %s made{detail::Unmade()};" % cls,
                    "        made.HeldFit::answered(row, given, std::move(answer));", "        return made;", "    }"]
        out += object_operator_lines(o, cls)
        stands = plan.object_stands_for(o)
        if stands:  # (lanes w813 and w819; the schema's "stands_for")
            out += ["    /// (Where a function takes an array, the object is its `%s`.)" % stands,
                    "    operator Input() const { return lent(%s); }" % cstr(stands)]
        out += ["    /// (The object that a method of another class answers: what `from` holds, after the method's call.)",
                "    static %s made_from(const detail::HeldFit &from, const detail::ObjectMethod &method, "
                "const detail::FunctionTable &table, const Arrays &own, const Keywords &params) {" % cls,
                "        %s made{detail::Unmade()};" % cls, "        static_cast<detail::HeldFit &>(made) = from;",
                "        made.become(method, table, own, params);", "        return made;", "    }",
                "", "protected:", "    explicit %s(detail::Unmade) {}" % cls]
    out = trail_docs(fold_bodies(out, _FOLD_ROWS)) + ["};", ""] + close_namespaces(path)
    if later is None:
        return out + behind
    later += behind
    return out


def verify_hpp(verify, top):
    """ABI 12 (lane CORE-VERIFY): `mojolearn::verify(tamper)` and `mojolearn::verify_coverage()`, from the manifest's
    "verify" tables: one call each (cpp/include/mojolearn/mojolearn.hpp `detail::verify_columns`: the C call, the core
    holding its process lock, the RESULT's fields read by name), one struct row per lane, the outcome and kind codes as the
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
              "/// it is not verified. `%s` names one lane to run (an estimator's class name or a function's path); empty" % verify["test"],
              "/// runs every lane."]),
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
        test = verify["test"]
        out.append("inline std::vector<%s> %s(%s) {" % (
            struct, func, "" if coverage else "bool tamper = false, const std::string &%s = std::string()" % test))
        flags = "0" if coverage else "tamper ? %d : 0" % verify["tamper"]
        lane = "%d" % verify["all"] if coverage else "%s.empty() ? %d : detail::verify_lane(%s)" % (
            test, verify["all"], test)
        out.append("    const std::vector<detail::VerifyColumn> c = detail::verify_columns(%s, %s, %s, {%s});" % (
            "true" if coverage else "false", flags, lane, ", ".join(json.dumps(n) for n, _ in fields)))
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


# ---- the conformance runner's registry (lane thin2-g1, adapters-dedup-PLAN.md Layer 3) -----------------------------
#
# The CASES are not generated: cpp/tests/conformance.cpp reads src/capi/tests/conformance.cases (tools/ops/
# conformance_cases.py writes it) through src/capi/tests/conformance_reader.h. What that file does not hold, and only the
# generated C++ knows, is written here as DATA (no case, no logic): the classes offered with a fit, every offered
# method's words, the functions offered, and each list-form method's per-output call by (class, method) (generic
# dispatch to the generated `<method>_outputs`). The facts the core answers (a fit's inputs, y kind, rank-3 X, whether
# score / intercept_ exist, a function's required arrays) are read from the core by the runner, never written here.
# (Deleted, lane thin2-g1: conformance_hpp, case_line, column_case, served_word, value_expr, number_literal,
# function_value_expr, function_conformance_lines, split_case_lines, REFUSED_BY_NAME, WHOLE_SKIPS, CONSTRUCT_KINDS,
# FUNCTION_ARRAY_TYPES, CASE_DTYPE_WORDS, FUNCTION_VALUE_KINDS and cpp/tests/conformance_generated.hpp; recoverable at
# c647e7a0cd.)


# (registry_hpp, the conformance runner's cpp/tests/registry_generated.hpp, went 2026-12-14 with cpp/tests/conformance.cpp:
# the C++ adapter's test is its forms test over the stub library, cpp/tests/stub_forms.cpp and OUT_FORMS)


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
            try:
                # (lane left-cpp: the Value arguments as `signature` writes them, one per name: python_positional less
                # the inputs, plus a tuple argument's keywords)
                values = [n for kind, n in slots(m) if kind in ("value", "array")]
            except (Refused, KeyError):
                values = []
            for kw in values:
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
    offered = [f for f in plans["functions"] if not function_reason(f)]
    bodies = plan.method_bodies(offered)
    for f in offered:
        if f["path"] in bodies:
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


#: what the forms test's typed cases call, recorded as the wrappers are written (class_lines, function_lines)
TYPED_FORMS = {"functions": {}, "estimators": {}}

#: where the forms test's typed entries go (a program of its own, built by tools/ops/adapter_forms.sh)
OUT_FORMS = "cpp/tests/stub_forms_typed.cpp"


def _cpp_value(kind, value):
    """The C++ Value of a case's value (a state handle argument: the model `state`)."""
    if kind == "estimator":
        return "Value(state)"
    if kind == "int":
        return "Value(std::int64_t{%d})" % int(value)
    if kind == "float":
        return "Value(%r)" % float(value)
    if kind == "bool":
        return "Value(%s)" % ("true" if value else "false")
    return "Value(std::string(%s))" % cstr(value)


def forms_typed_cpp(plans, left_classes, left_functions):
    """THE TYPED ENTRIES OF THE FORMS TEST (cpp/tests/stub_forms_typed.cpp): one generated function and one generated
    class per distinct signature shape (plan.forms_cases, of what this template wrote: FORMS, its LEFT ones out), each
    called with plain values over the stub library and its record (stub_last_call) checked."""
    cases = plan.forms_cases(plans, lambda c: c["path"] in TYPED_FORMS["functions"] and c["path"] not in left_functions,
                             lambda c: c["name"] in TYPED_FORMS["estimators"] and c["name"] not in left_classes,
                             language=LANG)
    # (expected_calls.json "array_data": array k is sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k; one static row per
    # k up to the largest k of any case: a fixed 8 rows read past the table for survival.schoenfeld_residuals' k = 8)
    n_rows = 1 + max([o // 10 for c in cases["functions"] for o in c["offsets"].values()] or [0])
    rows1 = ", ".join("{%s}" % ", ".join("%d" % (v + 10 * k) for v in (1, 2, 3)) for k in range(n_rows))
    rows2 = ", ".join("{%s}" % ", ".join("%d" % (v + 10 * k) for v in (1, 2, 3, 4)) for k in range(n_rows))
    state = TYPED_FORMS["estimators"].get(plan.FORMS_STATE_CLASS)
    out = ["// SPDX-License-Identifier: Apache-2.0", "//",
           "// GENERATED by tools/ops/gen_adapters.py --lang cpp from capi/mojolearn_api.json; do not edit.", "//",
           "// THE TYPED ENTRIES OF THE FORMS TEST (tools/ops/adapter_forms.sh): ONE generated function and ONE generated",
           "// class per distinct signature shape of the schema (tools/ops/adapter_templates/plan.py forms_cases), each",
           "// called with plain values over the stub library, which answers these functions by their real paths and",
           "// computes nothing; its record of the call (stub_last_call) shows the name, the arrays in order with their",
           "// ranks, shapes and sums, and each value's kind and value.",
           "#include <mojolearn/estimators.hpp>", "#include <mojolearn/functions.hpp>", "#include <mojolearn/mojolearn.hpp>",
           "#include <mojolearn/session_functions.hpp>", "", "#include <cstdio>", "#include <string>", "#include <vector>", "",
           'extern "C" std::int64_t stub_last_call(char *buf, std::int64_t cap, std::int64_t *length);', "",
           "namespace {", "", "using mojolearn::Input;", "using mojolearn::Value;", "", "int failures = 0;", "",
           "std::string last_call() {", "    std::int64_t n = 0;", "    stub_last_call(nullptr, 0, &n);",
           "    std::string s(static_cast<std::size_t>(n) + 1, '\\0');", "    stub_last_call(&s[0], n + 1, &n);",
           "    s.resize(static_cast<std::size_t>(n));", "    return s;", "}", "",
           "const double V1[%d][3] = {%s};" % (n_rows, rows1), "const double V2[%d][4] = {%s};" % (n_rows, rows2),
           "Input array_of(int rank, int k) { return rank == 2 ? Input(V2[k], 2, 2) : Input(V1[k], {3}); }"]
    if any(kind == "inout" for c in cases["functions"] for _a, kind in TYPED_FORMS["functions"][c["path"]]["order"]):
        # lane w682a: an in-place array is lent writable (mojolearn::InOut): its own copy of the same values, so the
        # record's sums are the read-only arrays' (emitted only when a case has one: no unused function otherwise)
        out += ["double W1[%d][3] = {%s};" % (n_rows, rows1), "double W2[%d][4] = {%s};" % (n_rows, rows2),
                "mojolearn::InOut inout_of(int rank, int k) {",
                "    return rank == 2 ? mojolearn::InOut(W2[k], {2, 2}) : mojolearn::InOut(W1[k], {3});", "}"]
    out += ["",
           "struct Line {", "    const char *head;", "    std::vector<const char *> parts;", "};", "",
           "// (`missed`: what a planted fault leaves out is counted there, not a failure)",
           "void check(const char *name, const std::string &record, const std::vector<Line> &expect, int *missed = nullptr) {",
           "    std::vector<std::string> lines;", "    std::size_t at = 0;",
           "    while (at <= record.size()) {", "        std::size_t end = record.find('\\n', at);",
           "        if (end == std::string::npos) end = record.size();",
           "        lines.push_back(record.substr(at, end - at));", "        at = end + 1;", "    }",
           "    // every expected line by its head (the arrays by name: their order is no meaning, expected_calls.json)",
           "    for (const Line &e : expect) {", "        const std::string head(e.head);",
           "        std::size_t found = lines.size();",
           "        for (std::size_t k = 0; k < lines.size() && found == lines.size(); ++k) {",
           "            if (lines[k] == head || lines[k].rfind(head + \" \", 0) == 0) found = k;", "        }",
           "        if (found == lines.size()) {",
           "            if (missed != nullptr) {", "                ++*missed;", "                continue;", "            }",
           "            std::fprintf(stderr, \"FAIL %s: no line '%s' in the record:\\n%s\\n\", name, e.head, record.c_str());",
           "            ++failures;", "            continue;", "        }", "        for (const char *p : e.parts) {",
           "            if (lines[found].find(p) == std::string::npos) {",
           "                if (missed != nullptr) {", "                    ++*missed;", "                    continue;",
           "                }",
           "                std::fprintf(stderr, \"FAIL %s: '%s' lacks '%s'\\n\", name, lines[found].c_str(), p);",
           "                ++failures;", "            }", "        }",
           "    }", "}", "",
           "void want(const char *name, bool holds) {", "    if (holds) return;", "    ++failures;",
           "    std::fprintf(stderr, \"FAIL %s\\n\", name);", "}", "",
           "template <class F>", "void run(const char *name, F call, const std::vector<Line> &expect) {",
           "    try {", "        call();", "        check(name, last_call(), expect);",
           "    } catch (const std::exception &e) {", "        ++failures;",
           "        std::fprintf(stderr, \"FAIL %s: %s\\n\", name, e.what());", "    }", "}", "",
           "}  // namespace", "", "int main() {",
           "    mojolearn::set_warning_handler([](const mojolearn::Warning &) {});"]

    def expect_cpp(expect):
        return "{%s}" % ", ".join("{%s, {%s}}" % (cstr(h), ", ".join(cstr(p) for p in parts)) for h, parts in expect)

    if state is not None:
        out.append("    mojolearn::%s state;" % state["cls"])
    for c in cases["functions"]:
        r = TYPED_FORMS["functions"][c["path"]]
        if (any(k == "estimator" for _n, k, _v, _r in c["values"]) and state is None) or (
                c["values"] and r["struct"] is None):
            # a case the wrapper cannot take as the expected call gives it: a gap, named by gen_adapters.py
            forms_expect.GAPS.append((LANG, "function", c["path"]))
            continue
        sent = {n: rank for n, _form, rank in c["arrays"]}
        args = []
        for a, kind in r["order"]:
            if a in sent:
                args.append("%s(%d, %d)" % ("inout_of" if kind == "inout" else "array_of", sent[a],
                                            c["offsets"][a] // 10))
            else:
                args.append("{}" if kind in ("list", "named") else "mojolearn::InOut()" if kind == "inout"
                            else "Input()")
        body = []
        if r["struct"] is not None:
            body.append("        %s::%s p;" % (r["scope"], r["struct"]))
            for n, k, v, _req in c["values"]:
                body.append("        p.%s = %s;" % (field_name(n), _cpp_value(k, v)))
            args.append("p")
        body.append("        (void)%s::%s(%s);" % (r["scope"], r["name"], ", ".join(args)))
        out += ["    run(%s, [&]() {" % cstr(c["path"])] + body + ["    }, %s);" % expect_cpp(c["expect"])]
        if not c["session"]:
            continue
        # lane w885: the same function called in a session, a tensor for each array
        args = ["{x_}" if kind == "list" and a in sent else "x_" if a in sent else "{}" for a, kind in r["order"]]
        body = ["        mojolearn::Session s_;",
                "        const std::int64_t x_ = s_.tensor(Input(V1[0], {3}));", "        (void)x_;"]
        if r["struct"] is not None:
            body.append("        %s::%s p;" % (r["scope"], r["struct"]))
            for n, k, v, _req in c["values"]:
                body.append("        p.%s = %s;" % (field_name(n), _cpp_value(k, v)))
            args.append("p")
        parts = c["path"].split(".")[:-1]
        body.append("        (void)s_.%s.%s(%s);" % (
            ".".join("%s()" % cpp_name(part, "module") for part in parts) or "functions()", r["name"], ", ".join(args)))
        out += ["    run(%s, [&]() {" % cstr(c["path"] + " in a session")] + body + [
            "    }, %s);" % expect_cpp(c["session"])]
    out += session_script_cpp(cases["session_calls"], expect_cpp)
    for c in cases["estimators"]:
        r = TYPED_FORMS["estimators"][c["name"]]
        body = ["        mojolearn::%s::Params p;" % r["cls"]]
        for n, k, v, _req in c["values"]:
            body.append("        p.%s = %s;" % (field_name(n, r["kwargs"]), _cpp_value(k, v)))
        body.append("        mojolearn::%s made(p);" % r["cls"])
        out += ["    run(%s, [&]() {" % cstr(c["name"])] + body + ["    }, %s);" % expect_cpp(c["expect"])]
    for core, r in TYPED_FORMS["estimators"].items():
        if not r.get("varargs") or state is None or core in left_classes:
            continue
        # lane w664 (the manifest's class-level "varargs"): the initializer-list and the variadic forms make the SAME C
        # call as the list field (one estimator-list value of the same two handles): their records are equal
        out += ["    run(%s, [&]() {" % cstr(core + " varargs"),
                "        mojolearn::%s a_, b_;" % state["cls"],
                "        mojolearn::%s::Params p;" % r["cls"],
                "        p.%s = Value::estimators({a_, b_});" % r["varargs"],
                "        mojolearn::%s listed(p);" % r["cls"],
                "        const std::string listed_ = last_call();",
                "        mojolearn::%s braced({a_, b_});" % r["cls"],
                "        const std::string braced_ = last_call();",
                "        mojolearn::%s varied(a_, b_);" % r["cls"],
                "        const std::string varied_ = last_call();",
                "        if (listed_.find(\"kind=ESTIMATOR_LIST\") == std::string::npos || braced_ != listed_ || "
                "varied_ != listed_) {",
                "            std::fprintf(stderr, \"FAIL %s varargs: the forms' records differ:\\n%%s\\n%%s\\n%%s\\n\", "
                "listed_.c_str(), braced_.c_str(), varied_.c_str());" % core,
                "            ++failures;",
                "        }",
                "    }, {});"]
    out += ["    std::printf(\"cpp stub forms (typed entries): %d failure(s)\\n\", failures);",
            "    return failures == 0 ? 0 : 1;", "}", ""]
    return "\n".join(out)


def session_script_cpp(script, expect_cpp):
    """lane w897: the session's script (expected_calls.json "session_calls") as this language writes it."""
    if script is None or script["class"] not in TYPED_FORMS["estimators"]:
        return []
    r, ids = TYPED_FORMS["estimators"][script["class"]], script["ids"]
    cls = "mojolearn::%s" % r["cls"]

    def checked(name, expect):
        return "        check(%s, last_call(), %s);" % (cstr(name), expect_cpp(expect))

    def access(path):
        parts = path.split(".")[:-1]
        return "s_." + (".".join("%s()" % cpp_name(part, "module") for part in parts) or "functions()")

    out = ["    run(\"an estimator in a session\", [&]() {", "        mojolearn::Session s_;",
           "        const std::int64_t x_ = s_.tensor(Input(V1[0], {3}));", "        %s::Params p;" % cls]
    for v in script["values"]:
        out.append("        p.%s = %s;" % (field_name(v["name"], r["kwargs"]), _cpp_value(v["kind"], v["value"])))
    out += ["        mojolearn::SessionEstimator est_ = s_.make<%s>(p);" % cls, checked("made", script["made"])]
    out += ["        want(\"%s is not sent\", last_call().find(\"t%s,\") == std::string::npos);" % (n, n)
            for n in script["absent"]]
    out += ["        want(\"fit answers the estimator\", &est_.fit(x_) == &est_);", checked("fit", script["fit"]),
            "        want(\"transform's tensor\", std::int64_t(est_.transform(x_)) == %d);" % ids["transform"],
            checked("transform", script["transform"]),
            "        want(\"fit_transform's tensor\", std::int64_t(est_.fit_transform(x_)) == %d);" % ids["fit_transform"],
            checked("fit_transform", script["fit_transform"]),
            "        want(\"the attribute's tensor\", std::int64_t(est_.attribute(%s)) == %d);" % (
                cstr(script["attribute"]), ids["attribute"]), checked("read", script["read"]),
            "        bool refused_ = false;", "        try {", "            est_.%s(x_);" % script["refused"]["member"],
            "        } catch (const std::exception &e) {",
            "            refused_ = std::string(e.what()).find(%s) != std::string::npos;" % cstr(script["refused"]["words"]),
            "        }", "        want(\"a member it has not\", refused_);",
            "        // PLANTED: a call that lost its keywords does not pass the check above",
            "        s_.make<%s>();" % cls, "        int missed_ = 0;",
            "        check(\"planted\", last_call(), %s, &missed_);" % expect_cpp(script["made"]),
            "        want(\"the planted lost keyword is caught\", missed_ > 0);", "    }, {});"]
    one = script["array"]
    if one is not None and one["path"] in TYPED_FORMS["functions"]:
        out += ["    run(\"an array of the caller's in a session\", [&]() {", "        mojolearn::Session s_;",
                "        (void)%s.%s(Input(V1[%d], {3}));" % (
                    access(one["path"]), TYPED_FORMS["functions"][one["path"]]["name"], int(one["data"][0]) // 10),
                "    }, %s);" % expect_cpp(one["expect"])]
    several = script["several"]
    if several is not None and several["path"] in TYPED_FORMS["functions"]:
        out += ["    run(\"several outputs in a session\", [&]() {", "        mojolearn::Session s_;",
                "        const mojolearn::SessionAnswer answer_ = %s.%s(std::int64_t(1), std::int64_t(1));" % (
                    access(several["path"]), TYPED_FORMS["functions"][several["path"]]["name"])]
        out += ["        want(\"%s\", answer_[%d] == %d && answer_.at(\"%s\") == %d);" % (n, k, ids[n], n, ids[n])
                for k, n in enumerate(several["leading"] + several["more"])] + ["    }, {});"]
    return out


CPP_ELEM = {"F32": "float", "F64": "double", "I32": "std::int32_t", "I64": "std::int64_t"}

CROSS_LANGUAGE_CPP = r'''#include <mojolearn/estimators.hpp>
#include <mojolearn/functions.hpp>

#include <stdlib.h>  // (lane w651: mkdtemp, POSIX, for the state cases' own temporary directory)
#include <unistd.h>  // (lane w843: where macOS declares it)

#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

int run = 0;

void line(const std::string &name, const std::string &part, const std::string &text) {
    std::cout << "XLANG\t" << name << "\t" << part << "\t" << text << "\n";
}

void refused(const std::string &name, const std::string &part, const std::string &text) {
    std::istringstream words(text);
    std::string word, one;
    while (words >> word) one += (one.empty() ? "" : " ") + word;
    line(name, part, "REFUSED\t" + one);
}

// the dtype word of the element type this program holds (the verdict compares it across languages)
template <class T>
const char *dtype_word() {
    if constexpr (std::is_same_v<T, float>) return "F32";
    else if constexpr (std::is_same_v<T, double>) return "F64";
    else if constexpr (std::is_same_v<T, std::int32_t>) return "I32";
    else return "I64";
}

// THE DIGEST of one answer: the core's function digest, ONE call. THE ANSWER'S FORM (every language's rule,
// adapter_templates/cross_language.py): rank 2, rows x cols (a vector n x 1, a number 1 x 1). The text is the digest,
// the dtype word and the rows x cols handed over.
template <class T>
std::string digest_of(const T *data, std::int64_t rows, std::int64_t cols) {
    return mojolearn::digest(mojolearn::Input(data, {rows, cols})) + "\t" + dtype_word<T>() + "\t" +
           std::to_string(rows) + "x" + std::to_string(cols);
}

std::string digest_any(const mojolearn::AnyArray &a) {
    const std::int64_t rank = a.rank();
    if (rank > 2) throw mojolearn::Error("ValueError: the output is of rank " + std::to_string(rank) +
                                         " (the test digests rank 2 at most)");
    const std::int64_t rows = rank == 0 ? 1 : a.extent(0), cols = rank == 2 ? a.extent(1) : 1;
    switch (a.dtype()) {
        case MOJOLEARN_DTYPE_F32: return digest_of(a.data<float>(), rows, cols);
        case MOJOLEARN_DTYPE_F64: return digest_of(a.data<double>(), rows, cols);
        case MOJOLEARN_DTYPE_I32: return digest_of(a.data<std::int32_t>(), rows, cols);
        case MOJOLEARN_DTYPE_I64: return digest_of(a.data<std::int64_t>(), rows, cols);
        default: throw mojolearn::Error("TypeError: the output is not one dense array of a model dtype");
    }
}

// (lane w669) THE DIGEST of a list of str (a text column's answer): handed to digest as that list (a TEXT array: the
// core's text digest, the same in every language); the dtype word TEXT and rows x cols its count x 1
std::string digest_texts(const std::vector<std::string> &values) {
    return mojolearn::digest(mojolearn::Input(values)) + "\tTEXT\t" + std::to_string(values.size()) + "x1";
}

// an estimator case: made by name with its values, fitted, its fitted digest, then its method as T. `steps` 0: X is
// rows x cols; t > 0: X is of rank 3, rows x t x (cols / t), the same row-major values (lane w620c: the Input of
// rank 3, which the runtime passes as one rank-3 strided descriptor)
template <class T>
void estimator(const std::string &name, const char *cls, const mojolearn::Keywords &values, bool fit,
               const std::vector<float> &x, std::int64_t rows, std::int64_t cols, std::int64_t steps,
               const mojolearn::Input &y, const char *method) {
    ++run;
    std::string part = fit ? "state" : (method ? method : "state");
    try {
        mojolearn::Estimator m(cls, values);
        const mojolearn::Input X = steps > 0 ? mojolearn::Input(x.data(), {rows, steps, cols / steps})
                                             : mojolearn::Input(x.data(), rows, cols);
        if (fit) {
            m.fit(X, y);
            line(name, "state", m.fitted_digest());
        }
        if (method != nullptr) {
            part = method;
            mojolearn::Matrix<T> answer = m.call<T>(method, X);
            line(name, part, digest_of(answer.data(), answer.rows(), answer.cols()));
        }
    } catch (const std::exception &e) {
        refused(name, part, e.what());
    }
}

// lane w646b (the attribute kind): a FITTED ATTRIBUTE read by name, the core's one attribute answer (Model::present:
// Outputs, a dense attribute its field named as itself, a composed one a field per Python field name), each listed
// field digested (a rank-0 number in its declared dtype, the dtype word of the case)
void attribute(const std::string &name, const char *cls, const mojolearn::Keywords &values,
               const std::vector<float> &x, std::int64_t rows, std::int64_t cols, std::int64_t steps,
               const mojolearn::Input &y, const char *attr, const std::vector<std::string> &fields,
               const std::vector<std::string> &parts, const std::vector<std::string> &dtypes) {
    ++run;
    std::string part = "state";
    try {
        mojolearn::Estimator m(cls, values);
        const mojolearn::Input X = steps > 0 ? mojolearn::Input(x.data(), {rows, steps, cols / steps})
                                             : mojolearn::Input(x.data(), rows, cols);
        m.fit(X, y);
        line(name, "state", m.fitted_digest());
        part = parts.front();
        const mojolearn::Outputs answer = m.present(attr);
        for (std::size_t f = 0; f < fields.size(); ++f) {  // small-loop(the attribute's listed fields)
            part = parts[f];
            const mojolearn::Outputs::Entry *e = answer.find(fields[f]);
            if (e == nullptr) throw mojolearn::Error("KeyError: the attribute's answer has no field " + fields[f]);
            if (e->array.rank() > 0 || e->kind != MOJOLEARN_OUTPUT_KIND_SCALAR) {
                line(name, part, digest_any(e->array));
            } else if (dtypes[f] == "I64") {
                const std::int64_t v = static_cast<std::int64_t>(e->number);
                line(name, part, digest_of(&v, 1, 1));
            } else if (dtypes[f] == "I32") {
                const std::int32_t v = static_cast<std::int32_t>(e->number);
                line(name, part, digest_of(&v, 1, 1));
            } else if (dtypes[f] == "F32") {
                const float v = static_cast<float>(e->number);
                line(name, part, digest_of(&v, 1, 1));
            } else {
                const double v = e->number;
                line(name, part, digest_of(&v, 1, 1));
            }
        }
    } catch (const std::exception &e) {
        refused(name, part, e.what());
    }
}

// a function case: called by its path with its arrays and values, its one output by name
void function(const std::string &name, const char *path, const char *output, const std::vector<const char *> &keys,
              const std::vector<mojolearn::Input> &arrays, const mojolearn::Keywords &values) {
    ++run;
    try {
        const mojolearn::detail::FunctionTable table(path);
        mojolearn::detail::Pack pack;
        pack.add_all(values);
        mojolearn::Outputs answer = table.call(keys.data(), arrays.data(), arrays.size(), pack);
        line(name, output, digest_any(answer.array(output)));
    } catch (const std::exception &e) {
        refused(name, output, e.what());
    }
}

}  // namespace

int main() {
    try {
        std::cout << "INSTALL_CHECK report " << mojolearn::runtime_report() << "\n";
    } catch (const std::exception &e) {
        std::cout << "INSTALL_CHECK error: " << e.what() << "\n";
        return 1;
    }
    using mojolearn::Value;
'''


def _cpp_numbers(dtype, data):
    return ", ".join(str(int(v)) if dtype in ("I32", "I64") else repr(float(v)) for v in data)


def cross_language_cpp(plans):
    """THE C++ CASE RUNNER of the one-time cross-language identity test (cpp/cross_language/cross_language.cpp;
    adapter_templates/cross_language.py: the cases and the lines printed). Run only by that test, as the install check's
    program of tools/ops/install_checks.sh's cpp unit (INSTALL_PROGRAM=cross_language): a fresh CMake project over the
    archive's package. Estimators by name (mojolearn::Estimator, fit, call<T>), functions by path (the generated
    wrappers' own FunctionTable call); every digest is the core's (fitted_digest, mojolearn::digest)."""
    cases = cross_language.cases(plans)
    out = ["// SPDX-License-Identifier: Apache-2.0", HEAD, "//"] + cross_language.notice("//") + [
        "//", "// The C++ case runner of the cross-language identity test (docs/verification/CROSS_LANGUAGE_ONCE.md):",
        "// every case of tools/ops/cross_language_cases.txt through the installed package; one line per digest.",
        "// Serial by nature: one case after another over one library load."]
    out += CROSS_LANGUAGE_CPP.split("\n")
    for c in cases:
        values = "mojolearn::Keywords{%s}" % ", ".join("{%s, %s}" % (cstr(n), _cpp_value(kind, v))
                                                        for n, kind, v in c["values"])
        out += ["    // %s" % c["case"], "    {"]
        if c["kind"] in ("estimator", "attribute"):
            rows, cols, xdata = c["x"]
            out.append("        const std::vector<float> x = {%s};" % _cpp_numbers("F32", xdata))
            y = "mojolearn::Input()"
            if c["y"] is not None:
                form, data = c["y"]
                dtype = "I32" if form == "labels" else "F32"
                out.append("        const std::vector<%s> y = {%s};" % (CPP_ELEM[dtype], _cpp_numbers(dtype, data)))
                y = "mojolearn::Input(y)"  # a 1-D y, its element type as given (int32 labels: the core encodes them)
            elem = CPP_ELEM[c["method_dtype"]] if c["method"] else "float"
            if c["kind"] == "attribute":
                # lane w646b (the attribute kind): fitted, then the attribute read by name (`attribute` above)
                fields = c["attribute_fields"]
                out.append("        attribute(%s, %s, %s, x, %d, %d, %d, %s, %s, {%s}, {%s}, {%s});" % (
                    cstr(c["case"]), cstr(c["estimator"]), values, rows, cols, c.get("x_steps", 0), y,
                    cstr(c["attribute"]), ", ".join(cstr(f) for f in fields),
                    ", ".join(cstr(cross_language.attribute_part(c["attribute"], f)) for f in fields),
                    ", ".join(cstr(d) for d in c["attribute_dtypes"])))
                out.append("    }")
                continue
            out.append("        estimator<%s>(%s, %s, %s, %s, x, %d, %d, %d, %s, %s);" % (
                elem, cstr(c["case"]), cstr(c["estimator"]), values, "true" if c["fit"] else "false", rows, cols,
                c.get("x_steps", 0), y, cstr(c["method"]) if c["method"] else "nullptr"))
        else:
            keys, inputs = [], []
            for j, (key, dtype, shape, data, _pos) in enumerate(c["arrays"]):
                out.append("        static const %s a%d[] = {%s};" % (CPP_ELEM[dtype], j, _cpp_numbers(dtype, data)))
                keys.append(cstr(key))
                host = "mojolearn::Input(a%d, {%s})" % (j, ", ".join(str(s) for s in shape))
                if c.get("dlpack"):
                    # lane w691 (the CPU DLPack element, cross_language.py `_dlpack_case`): the array lent as a kDLCPU
                    # tensor by the core (mojolearn::dlpack_lend), given as itself (Input::dlpack), freed once by its
                    # owner at the end of this block
                    # (a lend the core refuses leaves the owner empty: the call then refuses its NULL tensor in words,
                    # printed as the case's REFUSED line)
                    out.append("        mojolearn::DLPackTensor t%d;" % j)
                    out.append("        try { t%d = mojolearn::dlpack_lend(%s); } catch (const std::exception &) {}" % (
                        j, host))
                    host = "mojolearn::Input::dlpack(t%d)" % j
                inputs.append(host)
            out.append("        function(%s, %s, %s, {%s}, {%s}, %s);" % (
                cstr(c["case"]), cstr(c["path"]), cstr(c["output_name"]), ", ".join(keys), ", ".join(inputs), values))
        out.append("    }")
    out += _xl_states_cpp(plans)
    out += ['    std::cout << "XLANG_END\\t" << run << "\\n";', "    return 0;", "}", ""]
    return "\n".join(out)


def _xl_states_cpp(plans):
    """(lane w651) The state cases of the cross-language test (cross_language.state_cases) in the C++ runner, as a C++
    user writes them: `mojolearn::SingleCellData data; data.set(Input, ..., {{"slot", ...}, {"key", ...}})`, the
    generated write_h5ad / read_h5ad (`auto back = mojolearn::adapters::h5ad::read_h5ad(...)`, the container it
    returns), `back.get(...).array("data")`; `auto program = mojolearn::import_model(...)`, its run on the input by
    name and the first item of its per-output list. The names are the ones this template wrote (TYPED_FORMS); the h5ad
    file goes in a directory the runner makes (mkdtemp) and removes."""
    states = cross_language.state_cases(plans)
    if not states:
        return []
    methods = {e["name"]: {m["name"]: m for m in e["methods"]} for e in plans["estimators"]}
    fns, classes = TYPED_FORMS["functions"], TYPED_FORMS["estimators"]

    def fn(path, keywords):
        r = fns[path]
        return "%s::%s(%s::%s(), mojolearn::Keywords{%s})" % (r["scope"], r["name"], r["scope"], r["struct"],
                                                               keywords)

    out = ["    {", "        // (lane w651) the state cases' own temporary directory (the h5ad round trip writes its file "
           "there)", "        char dir[] = \"xlang_state_XXXXXX\";", "        const char *made = mkdtemp(dir);"]
    for c in states:
        out.append("        // %s" % c["case"])
        if c["form"] == "h5ad":
            if any(p not in fns for p in ("adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad",
                                          "adapters.single_cell.run")) or "SingleCellData" not in classes:
                cross_language.GAPS.append((c["case"], "the C++ adapter writes no write_h5ad, read_h5ad, "
                                                       "adapters.single_cell.run or SingleCellData"))
                continue
            cls = classes["SingleCellData"]["cls"]
            n_arrays = len(methods["SingleCellData"]["set"].get("arrays") or [])
            parts = c["elements"]
            out += ["        {", "            ++run;"]
            for j, (_slot, _key, dtype, _rows, _cols, data, _part) in enumerate(parts):
                if dtype == cross_language.TEXT_DTYPE:
                    # (lane w669) the text element: C++'s own list of str (the Input packs it once as a TEXT array)
                    out.append("            static const std::vector<std::string> e%d = {%s};" % (
                        j, ", ".join(cstr(v) for v in data)))
                    continue
                out.append("            static const %s e%d[] = {%s};" % (CPP_ELEM[dtype], j, _cpp_numbers(dtype, data)))
            out += ["            bool written = false;", "            std::string why;",
                    "            try {",
                    "                if (made == nullptr) throw mojolearn::Error(\"no temporary directory\");",
                    "                const std::string path = std::string(made) + \"/\" + %s;" % cstr(c["file"]),
                    "                mojolearn::%s data;" % cls]
            for j, (slot, key, dtype, rows, cols, _data, _part) in enumerate(parts):
                given = ("mojolearn::Input(e%d)" % j if dtype == cross_language.TEXT_DTYPE
                         else "mojolearn::Input(e%d, {%d, %d})" % (j, rows, cols))
                out.append("                data.set(%s, %smojolearn::Keywords{{\"slot\", %s}, "
                           "{\"key\", %s}});" % (given, "mojolearn::Input(), " * (n_arrays - 1),
                                                 _cpp_value("str", slot), _cpp_value("str", key)))
            # (lane w657a) one workflow step run by the core on the container (its outputs written into it)
            out += ["                %s;" % fn("adapters.single_cell.run", "{\"function\", %s}, {\"arguments\", %s}, "
                                                                          "{\"container\", Value(data)}" % (
                                                                              _cpp_value("str", c["step"]["function"]),
                                                                              _cpp_value("str", c["step"]["arguments"])))]
            out += ["                %s;" % fn("adapters.h5ad.write_h5ad", "{\"filepath\", Value(path)}, "
                                                                          "{\"adata\", Value(data)}"),
                    "                auto back = %s;" % fn("adapters.h5ad.read_h5ad", "{\"path\", Value(path)}"),
                    "                std::remove(path.c_str());",
                    "                written = true;"]
            for slot, key, dtype, _rows, _cols, _data, part in parts:
                # (lane w669) the text element's answer is C++'s list of str (Outputs::texts), digested as that list
                answer = ("digest_texts(got.texts(%s))" if dtype == cross_language.TEXT_DTYPE
                          else "digest_any(got.array(%s))") % cstr(c["get_output"])
                out += ["                try {",
                        "                    mojolearn::Outputs got = back.get(mojolearn::Keywords{{\"slot\", %s}, "
                        "{\"key\", %s}});" % (_cpp_value("str", slot), _cpp_value("str", key)),
                        "                    line(%s, %s, %s);" % (cstr(c["case"]), cstr(part), answer),
                        "                } catch (const std::exception &e) {",
                        "                    refused(%s, %s, e.what());" % (cstr(c["case"]), cstr(part)),
                        "                }"]
            out += ["            } catch (const std::exception &e) {", "                why = e.what();", "            }",
                    "            if (!written) {"]
            out += ["                refused(%s, %s, why);" % (cstr(c["case"]), cstr(p[6])) for p in parts]
            out += ["            }", "        }"]
        else:
            if "import_model" not in fns:
                cross_language.GAPS.append((c["case"], "the C++ adapter writes no import_model"))
                continue
            out += ["        {", "            ++run;", "            try {",
                    "                auto program = %s;" % fn("import_model", "{\"source\", %s}" % _cpp_value(
                        "str", c["source"]))]
            # (lane w705b) every input of the model, by its name
            for j, (_key, dtype, shape, data) in enumerate(c["inputs"]):
                out.append("                const std::vector<%s> x%d%s;" % (
                    CPP_ELEM[dtype], j, "(%d, %sf)" % (cross_language.input_count(shape), repr(float(c["fill"])))
                    if data is None else " = {%s}" % _cpp_numbers(dtype, data)))
            out += ["                mojolearn::Outputs answer = program.run({%s});" % ", ".join(
                        "{%s, mojolearn::Input(x%d.data(), {%s})}" % (cstr(i[0]), j, ", ".join(str(s) for s in i[2]))
                        for j, i in enumerate(c["inputs"])),
                    "                line(%s, %s, digest_any(answer.nested(%s)[%d].array()));" % (
                        cstr(c["case"]), cstr(c["output"]), cstr(c["list"]), c["index"]),
                    "            } catch (const std::exception &e) {",
                    "                refused(%s, %s, e.what());" % (cstr(c["case"]), cstr(c["output"])),
                    "            }", "        }"]
    return out + ["        if (made != nullptr) std::remove(made);", "    }"]


def render(manifest, conformance, function_conformance=None):
    # `function_conformance` (lane P3-W1B): conformance.cases' X records, handed over by gen_adapters.py, reaches
    # only plan.build_plans (lane thin2-g1: cpp/tests/conformance.cpp reads the cases from src/capi/tests/conformance.cases).
    # One table of names per C++ scope, shared by the three headers (a function and a constant of one module meet in
    # one namespace); namespace mojolearn starts with the runtime's names
    plan.manifest_facts_check(manifest)  # a manifest without the core's facts is refused in words (plan.MANIFEST_FACTS)
    top = {n: "the name %s, which the generated code uses" % n for n in SCOPE_RESERVED}
    top.update({n: "the runtime's %s" % n for n in RUNTIME_NAMES})
    scopes = {"mojolearn": top}
    # lane FIX-TEMPLATES: what the headers LEFT (a class, a (class, method), a function path) has no conformance row
    left_classes, left_functions = set(), set()
    # the manifest is read once (plan.build_plans); everything below renders plans
    plans = plan.build_plans(manifest, conformance, function_conformance)
    TYPED_FORMS["functions"].clear()
    TYPED_FORMS["estimators"].clear()
    CLASSES.clear()
    out = {OUT_ESTIMATORS: estimators_hpp(plans, top, left_classes)}
    out[OUT_FUNCTIONS] = functions_hpp(plans, top, scopes, left_functions)
    in_session = session_functions_hpp(plans)
    if in_session is not None:  # (a manifest with a Session: a test's small one has none)
        out[OUT_SESSION] = in_session
    out[OUT_CONSTANTS] = constants_hpp(plans, top, scopes)
    out[OUT_WORDS] = words_hpp(plans)
    out[OUT_FORMS] = forms_typed_cpp(plans, left_classes, left_functions)
    out[cross_language.RUNNERS["cpp"]] = cross_language_cpp(plans)  # the one-time cross-language identity test's
    return out


# ---- the catalog's view of an operation (adapter_templates/views.py) -----------------------------------------------

#: what holds for every C++ operation (views.WORDS): data for the catalog and the language's page
VIEW = {
    "import": "#include <mojolearn/functions.hpp>",
    "arrays": {
        "dense": "a mojolearn::MatrixView(data, rows, columns) of float, double, std::int32_t or std::int64_t, a "
                 "mojolearn::Matrix, or, for a vector, a std::vector, a std::array or (C++20) a std::span",
        "sparse": "a mojolearn::SparseMatrix", "table": "a mojolearn::Table", "text": "a std::vector<std::string>",
        "absent": "mojolearn::Input()"},
    "settings": "a model's as a field of its Params, a function's as a field of its struct <function>_params, under the "
                "parameter's own name: settings.n_clusters = 3; a method's by position, or by name in its last argument, "
                "mojolearn::Keywords{{\"name\", value}}; one left unset takes the default",
    "answers": "one array is a Matrix or an AnyArray and one number a number; several are an Outputs, read by name",
    "errors": "a mojolearn::Error (a std::runtime_error): what() is the library's message, kind() its class (ValueError, "
              "TypeError, ...), identifier() its stable code (INVALID_ARGUMENT, NOT_FITTED, ...) and field(\"argument\") the "
              "argument it is about; warnings() lists the warnings, whose details() says what each is",
    "lifetime": "the model frees its native memory when it is destroyed, or now by release(); it moves and is not copied; "
                "input arrays are read during the call only, except an array given to a constructor, which the model holds",
    "function_lifetime": "arrays are read during the call only; the answer owns its memory",
    "comment": "// %s", "make": "%s", "run": "%s;", "keep": "auto answer = %s;",
}


def view_entries(plans):
    """The catalog entries this adapter offers (views.entries), by the offer `render` uses."""
    estimators, left = cpp_offered(plans)
    CLASSES.clear()
    CLASSES.update((e["name"], cpp_name(e["name"], "estimator")) for e in estimators if not e["constructs"])
    functions = [f for f in plans["functions"] if function_reason(f) is None]
    left += [(f["path"], None, function_reason(f)) for f in plans["functions"] if function_reason(f)]
    OBJECT_ANSWERS.clear()
    OBJECT_ANSWERS.update(plan.object_answers(functions))
    return views.entries(plans, {e["name"]: e for e in estimators}, {f["path"]: f for f in functions}, left,
                         plan.method_bodies(functions), views.object_rows(functions))


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS), its declarations read from the text the writers above give."""
    p, where = entry["plan"], "cpp_template: %s" % entry["path"]

    def declared(lines, name, owner=""):
        # (a declaration at the class's or the namespace's own indent; its comments are no argument)
        text = re.sub(r" ?/\*.*?\*/", "", "\n".join(lines))
        pattern = r"^%s(?! |//|explicit )((?:template <[^\n(]*?> )?[\w:<>,&* ]*?[ &*])%s\(" % (owner, re.escape(name))
        return [h for h in views.heads(text, pattern) if not h["after"].startswith(";")]

    def signature(found, name):
        return "%s%s(%s)" % (found["match"].group(1), name, found["arguments"])

    def required(found, must=(), last=None):
        # the shortest call: the arguments without a default, those of the core names `must` (C++ gives a required one after
        # an optional one a default) and `last` (an argument, its value); one passed over before them is its default's text
        must = {cpp_name(n, "argument").rstrip("_") for n in must}
        said, end = [], 0
        for a in (views.argument(piece, "last") for piece in views.split(found["arguments"], angle=True)):
            given = a["default"] is None or a["name"].rstrip("_") in must or (last is not None and a["name"] == last[0])
            said.append(last[1] if last is not None and a["name"] == last[0] else a["name"] if given else
                        re.sub(r"\b(Input|InOut|Value|Points)\(", r"mojolearn::\1(", a["default"]))
            end = len(said) if given else end
        return ", ".join(said[:end])

    def method_call(found, m):
        needs = [n for n in dict.fromkeys(q["name"] for q in m["inputs"] + m["arrays"] + m["params"]) if n and views.needed(m, n)]
        formals = [views.argument(piece, "last")["name"] for piece in views.split(found["arguments"], angle=True)]
        named = [q["name"] for q in m["params"] if q["name"] in needs
                 and cpp_name(q["name"], "argument").rstrip("_") not in {f.rstrip("_") for f in formals}]
        last = None
        if named and formals and formals[-1].startswith("keywords"):
            last = formals[-1], "mojolearn::Keywords{%s}" % ", ".join("{%s, %s}" % (cstr(n), n) for n in named)
        return required(found, needs, last)

    if entry["kind"] == "object":
        cls = cpp_name(p["name"], "object")
        spelled = "::".join(["mojolearn"] + namespace_path(p["module"], where) + [cls])
        try:
            lines, kind = object_lines(p, {}, {}, []), object_lines(entry["class"], {}, {}, [])
        except (Refused, KeyError):
            return None  # (functions_hpp leaves it out too, with its reason)
        made = views.head(where, lines, r"^    explicit %s\((?!detail)" % re.escape(cls))
        methods = []
        for m in entry["class"]["kind"]["methods"]:
            name = "operator()" if m["name"] == "__call__" else cpp_name(m["name"], "method")
            found = declared(kind, name, "    ")
            if not found:
                raise views.NoDeclaration("%s.%s: the template wrote no member %s" % (where, m["name"], name))
            methods.append((m["name"], "model%s(%s)" % ("" if m["name"] == "__call__" else "." + name, required(found[0])),
                            signature(found[0], name), found[0]["match"].group(1).strip()))
        return views.object_view(entry, VIEW["import"], "%s model(%s);" % (spelled, required(made)),
                                 "%s(%s)" % (spelled, made["arguments"]), methods)
    renamed = {q["name"]: field_name(q["name"], entry["kind"] == "estimator" and bool(p.get("kwargs"))) for q in p["params"]}
    renamed = {core: field for core, field in renamed.items() if core != field}
    if entry["kind"] == "function":
        scope = "::".join(["mojolearn"] + namespace_path(p["module"], where))
        name = cpp_name(p["name"], "function")
        try:
            lines = function_lines(p, {}, scope)
        except (Refused, KeyError):
            return None  # (functions_hpp leaves it out too, with its reason)
        found = declared(lines, name)
        if not found:
            raise views.NoDeclaration("%s: the template wrote no function %s" % (where, name))
        needs, form = views.function_needs(p), TYPED_FORMS["functions"].get(p["path"]) or {}
        values = [q["name"] for q in p["params"] if q["name"] in needs and form.get("struct") and not q["dst_of"]]
        construct = "\n".join(["%s::%s settings;" % (scope, form["struct"])] + [
            "settings.%s = %s;" % (field_name(n), n) for n in values]) if values else ""
        return views.view(entry, VIEW["import"], construct, renamed=renamed,
                          calls={"call": "%s::%s(%s)" % (scope, name, required(
                              found[0], needs, ("params", "settings") if values else None))},
                          signatures={"call": signature(found[0], name)},
                          returns={"call": found[0]["match"].group(1).replace("inline ", "", 1).strip()})
    include = "#include <mojolearn/estimators.hpp>"
    if p["constructs"]:
        cls, name = cpp_name(p["constructs"][0], "estimator"), cpp_name(p["constructs"][1], "constructor")
        found = declared(estimators_hpp(views.subset(entry), {}).split("\n"), name, "    ")
        if not found:
            return None
        given = ", ".join("{%s, %s}" % (cstr(q["name"]), q["name"]) for q in p["params"] if q["required"])
        return views.view(entry, include, "auto model = mojolearn::%s::%s(%s);" % (cls, name, "{%s}" % given if given else ""),
                          signatures={"construct": signature(found[0], name)})
    cls = cpp_name(p["name"], "estimator")
    unwritten = set()
    try:
        lines = class_lines(p, {}, unwritten)
    except (Refused, KeyError):
        return None  # (estimators_hpp leaves it out too, with its reason)
    made = views.heads("\n".join(lines), r"^    (?:explicit )?%s\((?=(?:const Input &data, )?const Params &)"
                       % re.escape(cls))
    if not made:
        raise views.NoDeclaration("%s: the template wrote no constructor of Params" % where)
    named = [q["name"] for q in p["params"] if reading(q) == "named_arrays"]
    given = [views.argument(a, "last") for a in views.split(made[0]["arguments"], angle=True)]
    given = ["settings" if a["name"] == "params" else a["name"] for a in given
             if a["default"] is None or a["name"] == "params"]
    construct = ["mojolearn::%s::Params settings;" % cls]
    construct += ["settings.%s = %s;" % (field_name(q["name"], bool(p.get("kwargs"))), q["name"]) for q in p["params"]
                  if q["required"] and q["name"] not in named]
    construct.append("mojolearn::%s model(%s);" % (cls, ", ".join(given)))
    calls, signatures, returns, missing = {}, {"construct": "%s(%s)" % (cls, made[0]["arguments"])}, {}, []
    for shown, m in views.shown_methods(p, [m for m, _form in p["cpp_methods"]]):
        if m["constructor_fit"]:
            continue
        name = method_name(m)
        found = declared(lines, name, "    ")
        if not found:
            if (p["name"], m["name"]) not in unwritten:
                raise views.NoDeclaration("%s.%s: the template wrote no member %s" % (where, shown, name))
            missing.append("%s: C++ has no form of it" % shown)
            continue
        calls[shown] = "%s(%s)" % ("model" if name == "operator()" else "model." + name, method_call(found[0], m))
        signatures[shown] = signature(found[0], name)
        returns[shown] = found[0]["match"].group(1).strip()
    return views.view(entry, include, "\n".join(construct), calls, signatures, returns, renamed, missing)
