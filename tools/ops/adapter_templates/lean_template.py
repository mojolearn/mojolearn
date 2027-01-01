# SPDX-License-Identifier: Apache-2.0
"""THE LEAN 4 TEMPLATE (tools/ops/gen_adapters.py --lang lean; lane lean4, 2026-12-07).

Writes, from capi/mojolearn_api.json and the member conformance of capi/tests/conformance.d (and, for the package's
copy of the C header, the model of tools/ops/gen_core_header.py: src/capi/mojolearn_core.h.in and the C blocks of
src/capi/mojolearn_core_capi.mojo):

    lean/Mojolearn/Generated.lean                    imports every part below; lists what is not offered, with why
    lean/Mojolearn/Generated/Constants.lean          the schema hash (checked when the library loads), the interface
                                                     version, the package version, the public constants by module
    lean/Mojolearn/Generated/Estimators/PartNN.lean  per estimator: a structure holding its model, a `Params`
                                                     structure (one field per Python parameter), `new`, each method,
                                                     each fitted attribute, set/get params, clone, digests, saved state
    lean/Mojolearn/Generated/Functions/PartNN.lean   the public functions, in their modules' namespaces
    lean/Mojolearn/Generated/Constructors.lean       the named constructors (C56), in their classes' namespaces
    lean/Mojolearn/Generated/Verify.lean             `verify` and `verifyCoverage` (the core verify's tables)
    lean/StubFormsTyped.lean                         the forms test's typed entries (tools/ops/adapter_forms.sh lean)
    lean/c/mojolearn_lean_words.h                    the manifest's vendor, device, mode and warning words, the
                                                     state-keeping operations and ML_ENTRIES, the core functions
                                                     c/mojolearn_lean.c calls (read from it: r_glue.adapter_entries)
    lean/c/mojolearn_core.h                          THE PACKAGE STANDS ALONE: the core's C header as the package
                                                     carries it (core_header), so the package required with
                                                     `/ "lean"` (docs/release/LEAN4.md) reads nothing outside lean/;
                                                     the C file includes it beside itself

The runtime is hand-written and generic: lean/Mojolearn/Runtime.lean and lean/c/mojolearn_lean.c. Nothing here knows a
default, a check or a storage place: a parameter left `.unset` is not sent (the core's default); every refusal is the
core's text. The estimators and functions are split into parts of ESTIMATORS_PER_FILE / FUNCTIONS_PER_FILE so that
Lake builds them on every core at once (one module per part; they import the runtime only).

THE NAME RULE (one rule; a name it cannot give is NOT OFFERED with its reason; a rename is the rule's, documented):
  - an estimator keeps its Python class name (`Ridge`): a structure `Mojolearn.Ridge` holding the model, its namespace
    holding `Params`, `new` and the methods;
  - a parameter, method, attribute, function and argument takes Lean's lowerCamelCase of its Python name
    (`fit_intercept` -> `fitIntercept`, `predict_proba` -> `predictProba`, `r2_score` -> `r2Score`), leading and
    trailing underscores kept (`n_features_in_` -> `nFeaturesIn_`); X and y keep their names; a Lean keyword is
    written in guillemets where it is a binder or a field (`«from»`) and takes "_" where it is a definition's own
    name (`match` -> `match_`, its doc giving the core name); a dot or any other non-identifier character of a core
    name is "_" before the case conversion (`LanguageModelTrainer.parameter_registry` ->
    `LanguageModelTrainerParameterRegistry`, `conv1.weight_` -> `conv1Weight_`): lane adapter-names, the
    one name function of every adapter (adapter_templates/names.py `ident`);
  - a module becomes a namespace in UpperCamelCase (`metrics` -> `Mojolearn.Metrics`, `models.config` ->
    `Mojolearn.Models.Config`), + "Module" where that meets an estimator or a runtime name (`runtime` ->
    `Mojolearn.RuntimeModule`);
  - a constant keeps its Python name (`Mojolearn.Astro.GM_EARTH`);
  - A TAKEN NAME (lane w660, audit w660a; one escape everywhere, `taken_name`): Python's one name for two core
    methods (plan `public_taken`: forward / forward_tensor) gives the second the lowerCamelCase of its CORE name
    (`forwardTensor`), as every other method takes the lowerCamelCase of its Python name and as C++, Julia, Rust and Go
    name it; any other method or attribute whose name its class's namespace already holds (a generated helper such as
    `loadState`, the structure's `model` field, a protocol's `get` beside a method `get`, an earlier method) takes a
    trailing "_" until free (`loadState_`, `model_`, `get_`), as a Lean keyword does; a method's argument whose binder
    meets the model binder `m`, `kwargs`, a wrapper local or an earlier binder takes the same trailing "_" (`m_`,
    `state_`: `method_binder_map`), named so in a call by name (`(m_ := ...)`). Each escaped name's doc gives its
    core name. A method the runtime itself answers for every model (`vendorUsed`, `numericModeUsed`:
    RUNTIME_ANSWERED) is the runtime's, as in Python;
  - two names that meet in one namespace otherwise, or a name the runtime defines there, are refused (rule zero).

What is offered (lane lean4b, 2026-12-07: everything the other adapters offer): every estimator, method and function of
the manifest (`lean_offered`: the shared offer rule, then the runtime's own data LEAN_RULES, read from the plans of
plan.build_plans; this template reads no manifest entry itself), including
  - the neural surface's typed admissions (C54 array blocks, C55 tensor / tensors / state / int outputs, C59 admit
    methods, ragged / bytes / id X): `Runtime.callRich`, the block laid out in the declared order, the model's kept
    arrays where an array is declared "held";
  - the one-call construction's forms: a construction's named arrays ("construct_with"), its kept arrays
    ("held_arrays": an optimizer's params, param groups lifted by the core), a dict-delivered param, a fit-on-
    construction input (`BatchFeed.new batches`), a param grid / JSON-text param as one nested value (every array
    value lent: the core decides view or copy);
  - THE CORE FORMS (lane adapters-thin, plan.py): the list form of a method, a container attribute, a function output
    the core cuts or lists and digest(value) as one TREE are answered / sent through the runtime's one nested RESULT
    reader and one tree packer; this template emits no cut, no container and no structure encoder;
  - named constructors (C56: `BpeTokenizer.fromFiles`, in Generated/Constructors.lean);
  - Python's protocol methods: `size` (__len__), `items` (__iter__), `get` (__getitem__), `contains`, `call`, and a
    `ForIn IO` instance over `get` where the manifest marks both __len__ and __getitem__;
  - scalar method arguments (steps / h / start / end) as keywords by name (capi/mojolearn_core.h: "scalars travel as
    keywords, never as a fake X");
  - a fit's keyword arrays (eval_set, group_id: the "array_block" params) through the rich call when given;
  - named array lists (`Array (String × NDArray)`, each item "key.name"), sparse matrices (`NDArray.csr` / `.csc` /
    `.coo`) wherever an array goes, nested values with arrays inside (a construction's), and the functions filled from
    one value (the digest of any value: the structure encoder of lean/c/mojolearn_lean.c).
Function out= is not an argument: a Lean array is a value, so the output is returned (lean/README.md says so).
"""
import json
import re

from adapter_templates import names as name_rule  # (the module-level name: `names` is a local in this file)
from adapter_templates import plan
from adapter_templates import cross_language
from adapter_templates import forms_expect
from adapter_templates import views
from adapter_templates import r_glue  # api_header: the renderer of a package's copy of the core header (core_header)

LANG = "lean"
PKG = "lean"
#: the core's C header as the package carries it (core_header; c/mojolearn_lean.c includes it by this name)
CORE_HEADER = PKG + "/c/mojolearn_core.h"
#: the hand-written C file, whose core calls the words header lists (its ML_ENTRIES, r_glue.adapter_entries)
C_FILE = PKG + "/c/mojolearn_lean.c"
CORE_HEAD = """/* SPDX-License-Identifier: Apache-2.0
 * GENERATED by tools/ops/gen_adapters.py --lang lean from src/capi/mojolearn_core.h's inputs (tools/ops/
 * adapter_templates/lean_template.py core_header); do not edit.
 *
 * mojolearn_core.h as the Lean 4 package carries it, so that the package reads nothing outside lean/ (a user
 * requires it with subDir lean: docs/release/LEAN4.md): the core header's constants, types and function
 * declarations (c/mojolearn_lean.c resolves each C function into a pointer typed by its prototype), its include of
 * the estimators header replaced by MOJOLEARN_SCHEMA_HASH from capi/mojolearn_api.json (the one name the C file reads
 * from that header). */"""
HEAD = "-- GENERATED by tools/ops/gen_adapters.py --lang lean from capi/mojolearn_api.json; do not edit."
REGEN = ("-- Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_function_schema.py && "
         "python3 tools/ops/gen_adapters.py --lang lean.")
ESTIMATORS_PER_FILE = 40
FUNCTIONS_PER_FILE = 80

#: Lean 4's keywords and the command words an identifier cannot be (lane adapter-names: the one table, names.RESERVED,
#: shared with the generator check): written «name» where a name is free (a field, a binder), renamed with "_" where a
#: definition takes it (names.ident)
LEAN_KEYWORDS = name_rule.RESERVED["lean"]
#: the names the runtime defines in `Mojolearn` (lean/Mojolearn/Runtime.lean) and the core Lean names the generated
#: files use: no estimator, module namespace, top-level function or constant may take one
RUNTIME_NAMES = {
    "DType", "Buffer", "NDArray", "EstimatorPointed", "Estimator", "NestedEstimator", "Value", "Kwargs", "Arg", "Runtime",
    "column", "version", "verify", "verifyCoverage", "VerifyRow", "CoverageRow", "Generated", "Tests", "schemaHash",
    "load", "Tensor", "Points", "SessionEstimator",
    "abiVersion", "packageVersion", "Array", "String", "Float", "FloatArray", "ByteArray", "Option", "IO", "Bool",
    "Nat", "Int", "Int64", "UInt8", "UInt32", "UInt64", "USize", "Unit", "Except", "List", "Prod", "Init", "Lean",
    "Std", "Lake", "Mojolearn"}
#: the names every estimator's namespace defines (the generated helpers and Lean's own for a structure): a method or
#: attribute of such a name is refused
ESTIMATOR_RESERVED = {
    "new", "newIn", "model", "Params", "mk", "setParams", "getParam", "getParams", "clone", "digest", "trainingDigest",
    "numericModeUsed", "vendorUsed", "saveState", "loadState", "saveModel", "loadModel", "setAttr", "rec", "recOn",
    "casesOn",
    "noConfusion", "noConfusionType", "brecOn", "below", "binductionOn", "ibelow", "ctorIdx", "toCtorIdx", "injEq",
    "sizeOf_spec", "mk_injEq"}
#: lane w660: the names of ESTIMATOR_RESERVED that are the runtime's own answer to the core's method of that name
#: (Runtime.lean `mojolearn_common`: numericModeUsed / vendorUsed answer every model): such a method is the runtime's
#: (a RULE, as Python's "the method vendor_used is the runtime's"); a method of any other taken name is offered under
#: `taken_name`
RUNTIME_ANSWERED = {"numericModeUsed", "vendorUsed"}
#: the binders a generated method or function writes itself
METHOD_BINDERS = {"m", "X", "y", "kwargs", "sampleWeight", "p", "data", "bytes"}
#: the inputs the Lean runtime passes: X, y, sample_weight, and plan.KEYWORD_INPUTS as values of the call by name
LEAN_INPUTS = {"X", "y", "sample_weight"} | plan.KEYWORD_INPUTS
# (Deleted, lane thin8-g3: Y_CALL_OPS, the operations this template passed a y to (SCORE, TRANSFORM). A method's y is
# passed whenever the method states one; the core ignores a y the method does not read, as Python does: capi
# `_y_unread`, lane capi-root2.)
#: a rich output's kind word (lean/c/mojolearn_lean.c RK_*, Runtime.callRich): + 16 when the output may be absent.
#: (Deleted, lane thin4-g3: TEXT_FORMS, + 32 for a utf8 / json output the C file joined; the core answers a text output
#: as ONE TEXT value: thin3-core NEEDS 2, `member_result_text_join`.)
RICH_KIND_CODES = {"data": 0, "array": 0, "tensor": 1, "tensors": 2, "state": 3, "int": 4, "scalar": 5, "self": 6,
                   "none": 7}
#: X's form in a rich call (Runtime.callRich xForm): 0, as any method's (bytes and token ids too: lane del-g3, core12
#: last-g3 3, the core reads a rank-1 U8 / I64 X of an "x_dtype" method as one row and refuses another dtype in its
#: words; deleted: forms 1 / 2, this file's dtype check and 1 x n layout); ragged: 3 (the items as the array block's
#: "X" entries, joined by the core: lane thin4-g3)
X_FORM_ANY = 0
X_FORM_RAGGED = 3
#: Python's protocol methods in Lean (the manifest's "protocol"): the method's Lean name
PROTOCOL_NAMES = {"len": "size", "iter": "items", "getitem": "get", "contains": "contains", "call": "call",
                  # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit): `setItem m key value`
                  "setitem": "setItem"}
#: THE LEAN RULE DATA (docs/plans/ADAPTER_GENERATOR.md, per-language tables): what the Lean runtime offers differently
#: from plan.OFFER_RULES, read by `lean_method_reason` / `lean_estimator_reason` over the plans.
#:   inputs     the inputs a call carries (others: not offered); scalar inputs travel as keywords by name too
#:   protocols  Python's protocol methods and their Lean names
#:   forms      the output forms a plain (not rich) call answers
#:   fitless    a class offered without a fit: predict-only, a named constructor's, a family of rich methods ("rich")
LEAN_RULES = {
    "inputs": LEAN_INPUTS,
    "protocols": PROTOCOL_NAMES,
    "forms": ("self", "rows", "scalar", "result"),
    "fitless": "rich",
}
#: lane thin8-g3: the shared offer rule as Lean reads it for an admit method: an estimator's `check` method is offered
#: (the core answers it through the method's own query, capi `_causal_check_call`), not left to the top-level function
LEAN_OFFER_RULES = dict(plan.OFFER_RULES, check_is_function=False)
METHOD_DOCS = {
    "fit": "Fit the model on `X` (rows = samples, columns = features) and, where the estimator takes them, the targets "
           "or class labels `y`. Keywords are the Python fit method's, checked by the core.",
    "fit_predict": "Fit the model as `fit` does and return the training rows' predictions from the same call.",
    "fit_transform": "Fit the model as `fit` does and return the transformed training rows from the same call.",
    "partial_fit": "Fit the model on one more batch.",
    "predict": "The predictions of the fitted model for the rows of `X`: values, class labels as the fit saw them, or "
               "cluster numbers from 0.",
    "predict_proba": "The probability of each class (columns in the order of `classes_`) for each row of `X`.",
    "transform": "The rows of `X` transformed by the fitted model.",
    "inverse_transform": "Map transformed rows back to the original space.",
    "score": "The estimator's default score on `X` (and `y`): accuracy for a classifier, R^2 where the estimator serves "
             "it, the estimator's own score elsewhere.",
    "decision_function": "The decision function of the fitted model for the rows of `X`.",
    "predict_log_proba": "The log of the probability of each class (columns in the order of `classes_`).",
    "score_samples": "The score of each row of `X` under the fitted model.",
}
# (2026-12-16: GENERIC_DOC deleted, "Python's `<class>.<name>`: the core runs it and returns its output.": every method
# has its own "doc" or a standard name of python_template.METHOD_DOCS, which these keys cover; gen_member_schema.py
# `check_method` refuses any other)


Refused = name_rule.Refused  # what Lean cannot express, with the words


# ---- names


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def camel(name):
    """Lean's lowerCamelCase of a Python name: the parts between underscores joined, each after the first with its
    first letter upper-cased; leading underscores and one trailing underscore kept (`n_features_in_` ->
    `nFeaturesIn_`). A name of no parts is refused. Lane adapter-names: the name is first names.plain's (a dot of a
    scoped core name `Class.method` and any other non-identifier character "_", a lead before a digit), so a dotted
    or dashed core name gets a Lean name instead of being refused (`LanguageModelTrainer.parameter_registry`
    -> `LanguageModelTrainerParameterRegistry`). An argument named kwargs (SciPy's least_squares) is `kwargs_`: every
    definition's last binder is `kwargs`, the keywords by name."""
    if not isinstance(name, str):
        raise Refused("%r is not an identifier" % (name,))
    if name == "kwargs":
        return "kwargs_"
    name = name_rule.plain(LANG, name)
    lead = len(name) - len(name.lstrip("_"))
    core = name.strip("_")
    parts = [p for p in core.split("_") if p]
    if not parts:
        raise Refused("%r has no letters" % name)
    out = parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])
    return "_" * lead + out + ("_" if name.endswith("_") and core else "")


def pascal(module):
    """A module's namespace: each dotted part in UpperCamelCase (models.config -> Models.Config)."""
    out = []
    for part in module.split("."):
        # (lane adapter-names: each part names.plain's, so a dash or a leading digit gives a namespace too)
        part = name_rule.plain(LANG, part) if part else part
        pieces = [p for p in part.split("_") if p]
        if not pieces:
            raise Refused("module %r has an empty part" % module)
        out.append("".join(p[:1].upper() + p[1:] for p in pieces))
    return ".".join(out)


def ident(name, kind="param"):
    """A binder or field name (THE NAME RULE, names.ident: the one name function of every adapter): «name» when it is
    a Lean keyword (`kind` "param" for a binder, "field" for a structure field, "case_field" for a test case's)."""
    if not _IDENT.match(name):
        raise Refused("%r is not a Lean identifier" % name)
    return name_rule.ident(LANG, name, kind)


#: the kind (names.KINDS) of each definition `def_name` names
DEF_KINDS = {"the estimator": "estimator", "the method": "method", "the attribute": "attribute",
             "the function": "function", "the constant": "constant", "the namespace": "module",
             "the constructor": "method"}


def def_name(name, what):
    """A definition's own name (names.ident): a Lean keyword is RENAMED with "_" (`at` -> `at_`; lane adapter-names,
    it was refused: a «» definition name would be legal, but a caller could not write it with dot notation); the
    generated doc of a renamed definition gives its core name (`renamed_note`)."""
    if not _IDENT.match(name):
        raise Refused("%s %r is not a Lean identifier" % (what, name))
    return name_rule.ident(LANG, name, DEF_KINDS.get(what, "function"))


_OBJECT_NAMES = {}


def object_names_set(functions):
    """An object's Lean type name where a namespace of its own namespace has the same name (stats.Uniform beside the
    namespace Mojolearn.Stats.Uniform of the module stats.uniform): the name with "_" after it, the one escape
    (`taken_name`); every other object keeps `ident` of its name. Set once per render and per identifiers walk."""
    spaces = set()
    for f in functions:
        parts = [x for x in (f.get("lean_namespace") or "").split(".") if x]
        for k in range(len(parts)):
            spaces.add((".".join(parts[:k]), parts[k]))
    _OBJECT_NAMES.clear()
    for o in plan.objects(functions):
        space = o["kind"]["methods"][0]["function"]["lean_namespace"] or ""
        name = ident(o["name"])
        if (space, name) in spaces:
            _OBJECT_NAMES[o["name"]] = taken_name(name, {name})


def object_ident(name):
    """`ident` of an object's name, or its escaped name (`object_names_set`)."""
    return _OBJECT_NAMES.get(name, ident(name))


def taken_name(lname, taken):
    """Lane w660 (method parity): THE LEAN NAME OF A METHOD OR ATTRIBUTE WHOSE NAME IS TAKEN in its class's namespace
    (a generated helper or the structure's field: ESTIMATOR_RESERVED, `model`, `loadState`; a protocol's name; an
    earlier method of the class): `lname` with a trailing "_", repeated until it is free, the one escape this template
    gives a definition name (def_name renames a Lean keyword the same way, `at` -> `at_`; a «name» definition could
    not be written with dot notation). Its generated doc gives its core name. A free `lname` is returned as it is."""
    while lname in taken:
        lname += "_"
    return lname


def rule_camel(core):
    """What the plain rule (lowerCamelCase, nothing renamed) gives a core name, or None where it gives none (a dotted
    or otherwise non-identifier name): the name a definition has when names.ident did not rename it."""
    if not isinstance(core, str) or not _IDENT.match(core):
        return None
    try:
        return camel(core)
    except Refused:
        return None


def renamed_note(core, emitted, cameled=True, shown=None):
    """The doc sentence " Its core name is `core`." (names.renamed_doc; `shown` the name it gives instead) where the
    definition's Lean name is not the plain rule's form of its core name (a keyword renamed, a dotted or
    non-identifier name made one); "" otherwise."""
    return name_rule.renamed_note(rule_camel(core) if cameled else core, emitted, shown or core)


# ---- literals


def lean_string(text):
    """A Lean string literal: backslash, quote and control characters escaped, everything else as it is (UTF-8)."""
    return plan.quoted(text)


def doc_text(text):
    """Text inside a Lean doc comment: one line, and no comment delimiter (`-/` closes it, `/-` nests one)."""
    return " ".join(str(text).split()).replace("-/", "- /").replace("/-", "/ -")


def doc(text):
    return "/-- %s -/" % doc_text(text)


def lean_float(v):
    """A Float literal (parenthesized when negative; infinities and NaN as divisions, Lean has no literal for them)."""
    v = float(v)
    if v != v:
        return "(0.0 / 0.0)"
    if v in (float("inf"), float("-inf")):
        return "(1.0 / 0.0)" if v > 0 else "(-1.0 / 0.0)"
    text = repr(v).replace("e+", "e")
    return "(%s)" % text if text.startswith("-") else text


def lean_int(v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise Refused("%r is no integer" % (v,))
    if not -2 ** 63 <= v < 2 ** 63:
        raise Refused("the integer %d does not fit an Int64" % v)
    return "(%d)" % v if v < 0 else str(v)


def value_literal(v):
    """Any manifest value as a `Mojolearn.Value` literal."""
    if v is None:
        return "Value.none"
    if isinstance(v, bool):
        return "Value.bool %s" % ("true" if v else "false")
    if isinstance(v, int):
        return "Value.int %s" % lean_int(v)
    if isinstance(v, float):
        return "Value.float %s" % lean_float(v)
    if isinstance(v, str):
        return "Value.text %s" % lean_string(v)
    if isinstance(v, (list, tuple)):
        return "Value.list #[%s]" % ", ".join(value_literal(x) for x in v)
    if isinstance(v, dict):
        return "Value.map #[%s]" % ", ".join("(Value.text %s, %s)" % (lean_string(str(k)), value_literal(x))
                                             for k, x in v.items())
    raise Refused("a value of type %s has no Lean form" % type(v).__name__)


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def constant_literal(v):
    """(Lean type, literal) of a constant: its own Lean type where the value has one, else a `Value`."""
    if isinstance(v, bool):
        return "Bool", "true" if v else "false"
    if isinstance(v, int):
        return "Int64", lean_int(v)
    if isinstance(v, float):
        return "Float", lean_float(v)
    if isinstance(v, str):
        return "String", lean_string(v)
    if isinstance(v, list) and v:
        if all(isinstance(x, str) for x in v):
            return "Array String", "#[%s]" % ", ".join(lean_string(x) for x in v)
        if all(isinstance(x, bool) for x in v):
            return "Array Bool", "#[%s]" % ", ".join("true" if x else "false" for x in v)
        if all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            return "Array Int64", "#[%s]" % ", ".join(lean_int(x) for x in v)
        if all(_number(x) for x in v):
            return "Array Float", "#[%s]" % ", ".join(lean_float(x) for x in v)
    if isinstance(v, dict) and v and all(isinstance(k, str) for k in v):
        vals = list(v.values())
        if all(isinstance(x, int) and not isinstance(x, bool) for x in vals):
            return "Array (String × Int64)", "#[%s]" % ", ".join("(%s, %s)" % (lean_string(k), lean_int(x))
                                                                  for k, x in v.items())
        if all(_number(x) for x in vals):
            return "Array (String × Float)", "#[%s]" % ", ".join("(%s, %s)" % (lean_string(k), lean_float(x))
                                                                  for k, x in v.items())
        if all(isinstance(x, str) for x in vals):
            return "Array (String × String)", "#[%s]" % ", ".join("(%s, %s)" % (lean_string(k), lean_string(x))
                                                                   for k, x in v.items())
    return "Value", value_literal(v)


def default_text(p):
    """A parameter's default as its documentation shows it (the core's: never sent by the adapter)."""
    if p.get("required"):
        return None
    if p["has_default_number"]:
        return str(p["default_number"])
    d = p.get("default")
    if d is None:
        return "none"
    if isinstance(d, bool):
        return "true" if d else "false"
    try:
        return json.dumps(d, ensure_ascii=False)
    except (TypeError, ValueError):
        return "the core's"


def param_doc(p):
    text = str(p.get("doc") or "")
    if p.get("choices"):
        text += " One of: %s." % ", ".join(json.dumps(c, ensure_ascii=False) for c in p["choices"])
    if p.get("named_value"):
        # lane forms-b (plan "named_value": MultiLabelBinarizer classes): the value as Lean holds it, by its kind
        text += " Texts (`#[\"a\", \"b\"]`), exact integers (`.integers`) or numbers (an `NDArray`)."
    d = default_text(p)
    text += " Required." if d is None else " Default: `%s`." % d
    return doc(text.strip())


# ---- what Lean offers


def is_rich(m):
    """A method of the neural surface's typed forms (a C59 admission, a C54 array block, a C55 output kind, an input
    taken as given bytes / ids): called through `Runtime.callRich` (`rich_method_text`). The plan's `rich`."""
    return m["rich"]


def input_names(m):
    return [i["name"] for i in m["inputs"]]


def scalar_inputs(m):
    """The scalar inputs (steps / h / start / end): keywords by name (capi/mojolearn_core.h ABI 10: "scalars travel as
    keywords, never as a fake X")."""
    return [i["name"] for i in m["inputs"] if i["scalar"]]


def block_keywords(m):
    """A fit's keyword arrays (the manifest's "array_block" params: eval_set, group_id): the rich call's block when given
    (Julia's rich_kw), never named values."""
    return [p for p in m["params"] if p["array_block"]]


def lean_method_reason(m, rules=LEAN_RULES):
    """Why the Lean runtime has no form for a method, or None (offered): a reading of the method plan with LEAN_RULES."""
    if m["c_pending"]:
        return "C path: %s" % m["c_pending"]
    # (Deleted, lane thin8-g3 (core8 / capi-root2: Sequential.check and CausalLM.check are the core check of the state,
    # answered by mojolearn_member_call_named for the method's own query): this template's leaving out of an estimator's
    # `check` method in favour of the top-level check function. The method is offered as any admit method.)
    if m["hidden"]:
        # the adapter's own call: the one-call construction hands the kept / delivered arrays over itself
        return "the adapter's own call (a hidden method of the construction): no public method"
    if m["protocol"] and m["protocol"] not in rules["protocols"]:
        return "Python's %s protocol has no Lean form" % m["protocol"]
    if m["rich"]:
        if m["call"] == "admit":
            return plan.method_left_reason(m, LEAN_OFFER_RULES)
        other = [n for n in input_names(m) if n not in rules["inputs"] and n not in scalar_inputs(m)]
        if other:
            return "takes %s: no argument of the C library carries it" % ", ".join(other)
        return None
    other = [n for n in input_names(m) if n not in rules["inputs"] and n not in scalar_inputs(m)]
    if other:
        return "takes %s: no argument of the C library carries it" % ", ".join(other)
    y = next((i for i in m["inputs"] if i["name"] == "y"), None)
    if y is not None and y["class_codes"] and not y["labels"] and m["op"] in ("FIT", "PARTIAL_FIT"):
        # (audit w660a, method parity: a FIT's only, as go_template.go_method_reason refuses it; a non-fit method's y
        # of class codes (LabelEncoder.inverse_transform's codes, EllipticEnvelope.score's y) is passed as given, the
        # core reading it where the method does (capi `_y_unread`), as Go's Model.callResult passes it)
        return "its y is class codes the core does not take as labels here: encoding labels is the core's"
    form = m["output_form"]
    # (lane w620c, a parity defect: "returns the model from an operation that is not a fit: the runtime has no such
    # call" left 129 methods out of Lean, TfidfTransformer / FeatureHasher / DictVectorizer whole (their fit is such an
    # operation): the C shim answers such a call through the RESULT call, lean/c/mojolearn_lean.c `to_result0`, and the
    # wrapper returns nothing, as a fit's does (method_text))
    # (Deleted, lane w660: "one number from an operation that is not SCORE: mojolearn_member_call answers a value for
    # SCORE only", which left Cholesky.profile_jitter and the trees' get_depth / get_n_leaves out of Lean. Every Lean
    # call is mojolearn_member_call_named, and lean/c/mojolearn_lean.c `ml_lean_call` already asks a scalar output's
    # call for its value AND a RESULT (`scalar ? &value : NULL, (scalar || to_result) ? &result : NULL`), answering the
    # RESULT's one field (`ml_result_value`: a count one rank-0 Int64, else one Float64, core/member_host_door.mojo) and
    # the value word when the core kept none: Go's `scalarAs` read. No C change; a SCORE's call is unchanged.)
    if form not in rules["forms"]:
        return "an output of form %s has no Lean form" % form
    return None


def lean_estimator_reason(e):
    """Why the estimator is not offered in Lean, or None: a reading of the estimator plan."""
    if e["c_pending"]:
        return "C path: %s" % e["c_pending"]
    if not e["routed"]:
        return e["reason"]
    if e["role"] in ("spec", "splitter") or plan.offered_without_fit(e, LEAN_RULES):
        return None
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    if fit is None:
        return "no fit method"
    if e["construct_input"]:
        return None   # its constructor takes the data (or the input's items) and fits in the same call
    why = lean_method_reason(fit)
    return "fit %s" % why if why else None


def held_param(e):
    """(param, lift) of the construction's kept arrays (the plan's `held`: an optimizer's params; `lift`: the class the
    core lifts each param group into, when the delivering method names one), or (None, False)."""
    if not e["held"]:
        return None, False
    h = e["held"][0]
    return e["params"][h["param_index"]], bool(h["lift"])


def named_arrays_param(e):
    """The "construct_with" param whose named arrays are the construction's block (its method in the manifest), or
    None."""
    k = e["named_arrays_index"]
    if k is None or not any(m["name"] == e["construct_with"] for m in e["methods"]):
        return None
    return e["params"][k]


def tree_param(p):
    """A param whose nested value goes as ONE TREE value (a param_grid, a "json_text" param): the plan's `tree`."""
    return p["tree"]


def of_items_name(vp):
    """The varargs constructor's Lean name (`varargs_lean`: Sequential's `layers` -> `ofLayers`)."""
    stem = camel(vp["name"])
    return def_name("of" + stem[:1].upper() + stem[1:], "the constructor")


def own_definitions(e):
    """Lane w701: the names this template defines in class `e`'s namespace beside its methods (the manifest's "varargs":
    `ofLayers`; its "sequence_of": `size`, `get`), taken before the methods are named, so a core method of such a name
    is escaped as any taken name is (`taken_name`); empty for every other class."""
    own = set()
    if e.get("varargs_param") is not None:
        own.add(of_items_name(e["varargs_param"]))
    if e.get("sequence_of"):
        own |= {"size", "get"}
    return own


def lean_offered(plans):
    """(estimators, left): the estimators Lean offers, each with `offered_methods` (with their Lean names), and
    `offered_attributes`; every estimator, method and attribute left out with its reason."""
    out, left = [], []
    seen = set()
    for e in plan.plans_of(plans)["estimators"]:
        why = lean_estimator_reason(e)
        name = e["name"]
        if why is None and e["constructs"]:
            # C56: a named constructor ("BpeTokenizer.from_files") is no type of its own: a static constructor
            # of its class (`constructors_text`, Generated/Constructors.lean), judged there against the class
            try:
                cls, ctor = e["constructs"]
                def_name(camel(ctor), "the constructor")
                for p in e["params"]:
                    ident(camel(p["name"]))
                construction_lines(e, "P", "f", name, cls, cls)
            except Refused as r:
                left.append((name, None, "Lean: %s" % r))
                continue
            out.append(dict(e, named_ctor=(cls, ctor), offered_methods=[], offered_attributes=[]))
            continue
        if why is None:
            try:
                if def_name(name, "the estimator") != name:
                    # (lane adapter-names: the class name is the structure's everywhere, so it is not renamed)
                    raise Refused("the estimator %s is a Lean keyword" % name)
                if name in RUNTIME_NAMES:
                    raise Refused("the name %s is the runtime's" % name)
                if name in seen:
                    raise Refused("the name %s is taken twice" % name)
                fields = {}
                for p in e["params"]:
                    c = camel(p["name"])
                    ident(c)
                    if c in fields:
                        raise Refused("parameters %s and %s are both %s in Lean" % (fields[c], p["name"], c))
                    fields[c] = p["name"]
            except Refused as r:
                why = "Lean: %s" % r
        if why:
            left.append((name, None, why))
            continue
        seen.add(name)
        taken = set(ESTIMATOR_RESERVED) | own_definitions(e)
        methods, attrs, has_fit = [], [], False
        for m in e["methods"]:
            if m["name"] == "fit" and e["construct_input"]:
                has_fit = True   # its constructor takes the data and fits (`new (data : NDArray)`)
                continue
            why = lean_method_reason(m)
            lname = None
            escaped = False
            if why is None:
                try:
                    if m["protocol"]:
                        lname = LEAN_RULES["protocols"][m["protocol"]]
                    else:
                        lname = def_name(camel(m["public"]), "the method")
                        if lname in taken and m.get("public_taken"):
                            # lane w660 (method parity; was LEFT "the name forward is taken in Conv2d's namespace",
                            # 28): Python's ONE name for two core methods (Conv2d's forward on arrays and forward_tensor
                            # on a tape tensor id, plan `public_taken`) is the second's CORE name, as C++, Julia, Rust
                            # and Go name it (forwardTensor); its doc gives the core name (method_doc). Only a name
                            # that was taken changes
                            lname = def_name(camel(m["name"]), "the method")
                    if lname in taken and lname in RUNTIME_ANSWERED:
                        # (a RULE, as Python's: the runtime's function of this name answers the core's same method
                        # for every model)
                        raise Refused("the method %s is the runtime's %s, which answers it for every model" % (
                            m["name"], lname))
                    if lname in taken:
                        # lane w660: THE LEAN NAME OF A TAKEN NAME (`taken_name`; was LEFT "the name ... is taken in
                        # ...'s namespace"): a trailing "_", as def_name renames a Lean keyword
                        lname, escaped = taken_name(lname, taken), True
                    method_binders(m)
                    if m["rich"] or block_keywords(m):
                        rich_outputs_literal(m)
                except Refused as r:
                    why = "Lean: %s" % r
            if why:
                left.append((name, m["name"], why))
                continue
            taken.add(lname)
            methods.append(dict(m, lean_name=lname, lean_escaped=escaped))
            if m["name"] == "fit":
                has_fit = True
        if not has_fit and e["role"] not in ("spec", "splitter") and not plan.offered_without_fit(e, LEAN_RULES):
            left.append((name, None, "Lean: its fit method is not offered"))
            continue
        try:
            construction_lines(e, "Params", "new", name, name, name)
        except Refused as r:
            left.append((name, None, "Lean: %s" % r))
            continue
        for a in e["attributes"]:
            why = None
            lname = None
            if a["c_pending"]:
                why = "C path: %s" % a["c_pending"]
            else:
                try:
                    lname = def_name(camel(a["name"]), "the attribute")
                    # lane w660: a taken name (the structure's `model` field: GEE.model) is escaped as a method's is
                    # (`taken_name`); its doc gives the core name (renamed_note)
                    lname = taken_name(lname, taken)
                except Refused as r:
                    why = "Lean: %s" % r
            if why:
                left.append((name, a["name"], why))
                continue
            taken.add(lname)
            attrs.append(dict(a, lean_name=lname))
        out.append(dict(e, offered_methods=methods, offered_attributes=attrs, lean_taken=taken))
    return out, left


def method_binder_map(m):
    """THE LEAN BINDERS of a method's arguments: ({(kind, core name): binder}, [binder, ...] in order), kind "input"
    (X, y, sampleWeight, the keyword and scalar inputs), "array" (a rich method's arrays, not the held ones) or "param"
    (its keywords). The name rule (lowerCamelCase); audit w660a (method parity; was LEFT "its argument m meets another
    argument or a name the wrapper uses": Session.eye's and Sobol.random_base2's `m`, LanguageModelTrainer.load_state_dict's
    `m` beside the model binder `m`, Sequential.load_state_dict's keyword `state` beside its array `state`): a binder
    that meets an earlier one or a name the wrapper uses takes a trailing "_" until it is free (`m_`, `state_`), the
    escape `taken_name` gives a method name; Lean's call by name uses that binder (`(m_ := ...)`), and the method's doc
    says so (`binder_note`). A method none of whose binders meet keeps its binders as they were."""
    binders, order = {}, []
    seen = {"m", "kwargs", "blk_", "held_"}   # the wrapper's own binders and locals (its locals end in "_")
    # (lane mlb-fix: a label-set method's one binder is its plan's variadic array "y"; the plan gives it no inputs.
    # Deleted: this function's own reading of "python_ragged", which named y twice once the plan made it an array)
    entries = [("input", n, camel(n) if n not in ("X", "y") else n) for n in input_names(m)]
    entries += [("array", a["name"], camel(a["name"])) for a in m["arrays"] if not a["held"] and not a["held_by"]]
    entries += [("param", q["name"], camel(q["name"])) for q in m["params"]]
    for kind, core, c in entries:
        c = taken_name(c, seen)
        ident(c)
        seen.add(c)
        binders.setdefault((kind, core), c)
        order.append(c)
    return binders, order


def method_binders(m):
    """The Lean binders of a method's arguments in order (`method_binder_map`)."""
    return method_binder_map(m)[1]


def binder(m, kind, core):
    """The Lean binder (before `ident`) of the method's argument `core` of `kind` (`method_binder_map`); a name the map
    does not list (a held_by param read only as the model's held arrays) takes the plain rule."""
    return method_binder_map(m)[0].get((kind, core), core if core in ("X", "y") else camel(core))


def binder_any(m, core):
    """The binder of a core name of the rich call's positional order: its array's, else its input's, else its
    keyword's (Sequential.load_state_dict's positional `state` is the mapping array; its path keyword is `state_`)."""
    found = method_binder_map(m)[0]
    for kind in ("array", "input", "param"):
        if (kind, core) in found:
            return found[(kind, core)]
    return core if core in ("X", "y") else camel(core)


def binder_note(m):
    """Audit w660a: the doc words of a method's escaped binders (`method_binder_map`): "Its argument `m_` is the core's
    `m`." for each; "" when none was escaped (every method before)."""
    notes = []
    for (_kind, core), b in method_binder_map(m)[0].items():
        plain = core if core in ("X", "y") else camel(core)
        if b != plain:
            notes.append(" Its argument `%s` is the core's `%s` (named `(%s := ...)`)." % (b, core, b))
    return "".join(notes)


# ---- namespaces of the modules


def module_namespaces(plans, estimators):
    """{Python module: its Lean namespace under Mojolearn, or a Refused} (the name rule)."""
    plans = plan.plans_of(plans)
    taken = set(RUNTIME_NAMES) | {e["name"] for e in estimators}
    found, used = {}, {}
    for x in plans["functions"] + plans["constants"]:
        module = x.get("module")
        if not module or module in found:
            continue
        try:
            ns = pascal(module)
            if ns.split(".")[0] in taken:
                head, _, rest = ns.partition(".")
                ns = head + "Module" + ("." + rest if rest else "")
            if ns.split(".")[0] in taken:
                raise Refused("module %s's namespace %s is taken" % (module, ns))
            for part in ns.split("."):
                if def_name(part, "the namespace") != part:
                    raise Refused("module %s's namespace part %s is a Lean keyword" % (module, part))
            if ns in used:
                raise Refused("module %s's namespace %s is also module %s's" % (module, ns, used[ns]))
            found[module] = ns
            used[ns] = module
        except Refused as r:
            found[module] = r
    return found


# ---- the estimators


def lean_strings(items):
    return "#[%s]" % ", ".join(lean_string(x) for x in items)


# (Deleted, lane adapters-thin, THE CORE FORMS: `method_container`, `contained` and `attribute_container`, the
# Runtime.contain / csrRecord / natOf wrapping of a read. The core answers a container attribute as a nested RESULT
# (MOJOLEARN_PRESENT_RESULT), which Runtime.attr reads with the C file's one nested reader; a method's output is the
# core's answer as it is.)


#: audit adopt-jl-lean: the C library's dtype words (capi/mojolearn_core.h MOJOLEARN_DTYPE_*) a dense attribute is read in
DENSE_DTYPE_WORDS = {"F32": 0, "F64": 1, "I32": 2, "I64": 3}


# (lane adopt-jl-lean, core-forms B1: `keyed_states_read`, Runtime.containDict over two reads, is deleted: the core
# answers a keyed state attribute as NAMED_STATES in its one present RESULT)


# (Deleted, lane thin5-g3: `python_container_read`, the flat Runtime.contain list thin2-g3 restored for the six
# attributes whose container only Python presented. The core writes the records / named / ragged / rows_tuple
# containers nested for every language (core/member_container_result.mojo `_python_forms`, plan CORE_CONTAINERS), so
# MCMC.last_state, {Byte,}LanguageModelConfig.parameter_shapes and the retired parallel query holder / the retired reference-sharded k-NN holder
# .last_shards_ are read as any container attribute; LogisticRegressionCV.scores_ (labels_dict: lane core-asks, the
# core's mapping over the labels, MOJOLEARN_PRESENT_RESULT) is read the same way.)


def method_doc(e, m):
    pname = m["public"]
    # (lane adapters-thin: a list-form method carries the SPLIT rule's words, plan.split_doc; the core answers the list)
    split = (" " + plan.split_doc(m["list_form"])) if m.get("list_form") else ""
    # (lane adapter-names: a renamed method's doc gives its core name)
    note = "" if m.get("protocol") or not m.get("lean_name") else renamed_note(
        pname, m["lean_name"], shown="%s.%s" % (e["name"], m["name"]))
    if m.get("lean_escaped") and m.get("protocol"):
        # lane w660: a protocol's name escaped (`taken_name`: HFConfig's __getitem__ beside its own `get`) says so
        note = " " + name_rule.renamed_doc("%s.%s" % (e["name"], m["name"]))
    # (2026-12-16: the method's own text, the schema's method "doc", before the text of its standard name; then its
    # keywords' and outputs' texts, `method_values_doc`, which Lean's hover shows with it)
    # (audit w660a: an escaped binder says which core argument it is, `binder_note`; "" for every other method)
    return doc((m.get("doc") or METHOD_DOCS[pname]) + "".join(plan.method_notes(m, METHOD_NOTES)) + table_doc(e, m) + split
               + note + binder_note(m) + method_values_doc(m))


def method_values_doc(m):
    """(2026-12-16) A method's keywords (name, default, text) and outputs (name, text) as sentences after its own text
    (the schema's param and output "doc"); "" when none carries a text."""
    keys = ["`%s` (%s): %s" % (p["name"],
                               "required" if p.get("required") else "default %s" % json.dumps(p.get("default")),
                               " ".join(p["doc"].split()).rstrip("."))
            for p in m.get("params") or [] if p.get("doc")]
    outs = ["`%s`: %s" % (o["name"], " ".join(o["doc"].split()).rstrip("."))
            for o in m.get("outputs") or [] if o.get("doc")]
    arrays = ["`%s`: %s" % (a["name"], " ".join(a["doc"].split()).rstrip("."))
              for a in m.get("arrays") or [] if a.get("doc")]
    return (((" Arrays: " + "; ".join(arrays) + ".") if arrays else "")
            + ((" Keywords: " + "; ".join(keys) + ".") if keys else "")
            + ((" Outputs: " + "; ".join(outs) + ".") if outs else ""))


def table_doc(e, m):
    """Lane forms-c (plan `x_table`, `text_x`, TABLE_FORM "lean"): X is an `NDArray`, and a `Table` is one (`Coe`:
    `Table.toNDArray`, Runtime.lean), so every method whose X may be a table takes it as it is; the doc says so where
    the estimator's family reads text and categorical columns (GradientBoosting's cat_features)."""
    if m.get("x_table") and e.get("text_x"):
        return " `X` may be a `Table`: numbers, texts and categorical codes by column (`cat_features`)."
    return ""


#: what a method also takes, a sentence each (plan.method_notes)
METHOD_NOTES = {
    "x_rank4": " `X` may be images: an NDArray of shape #[n, c, h, w].",
    "fit_keywords_of": " Other `kwargs` are the fit keywords of the estimator given as `%s`.",
    "label_sets": " `y` is one NDArray of labels (numbers or texts) per sample.",
}


# (Deleted, lane mlb-fix: `label_sets`, this template's own reading of the manifest's "python_ragged" (8 lines). The
# plan says it: `label_sets` true and one variadic array "y" (plan.method_plan); `label_sets_text` renders it.)


def label_sets_text(e, m, slot):
    """THE LABEL SETS (plan `label_sets`: MultiLabelBinarizer's fit / transform / fit_transform; core8,
    core/member_call_forms.mojo `member_call_label_sets`): the samples' label sets as `Array NDArray` (one array of
    numbers or texts per sample), sent as the array block's entries named as the plan's one variadic array ("y"); ONE
    Runtime.callRich with no X, no y and no outputs named (the answer read whole, as Runtime.call reads it). The core
    joins and counts the items; nothing is flattened or counted here."""
    sets = [a for a in m["arrays"] if a["variadic"]]
    args = ["(m : %s)" % e["name"]]
    blocks, given = [], []
    for a in sets:
        c = ident(binder(m, "array", a["name"])) if a["name"] not in ("X", "y") else a["name"]
        args.append("(%s : Array NDArray)" % c)
        blocks.append("Runtime.blockMany %s %s" % (lean_string(a["name"]), c))
    for q in m["params"]:
        c = ident(binder(m, "param", q["name"]))
        args.append("(%s : Arg := .unset)" % c)
        given.append("(%s, %s)" % (lean_string(q["name"]), c))
    args.append("(kwargs : Kwargs := #[])")
    kw = "(Runtime.given #[%s] kwargs)" % ", ".join(given) if given else "kwargs"
    call = "Runtime.callRich m.model %d %s Option.none Option.none Option.none 0 #[] %s (%s) #[]" % (
        slot, lean_string(m["name"]), kw, " ++ ".join(blocks))
    if m["op"] in ("FIT", "PARTIAL_FIT") and m["output_form"] == "self" and not m["fit_output"]:
        return [method_doc(e, m), "def %s %s : IO Unit := do" % (m["lean_name"], " ".join(args)),
                "  let _ ← %s" % call]
    return [method_doc(e, m), "def %s %s : IO Value :=" % (m["lean_name"], " ".join(args)), "  %s" % call]


def method_text(e, m, slot):
    """One method: its signature (X, y as the method takes them, the other inputs and keywords by name, `kwargs`) and
    its ONE runtime call with its slot (the slot's core words are read once)."""
    names = {i["name"]: i for i in m["inputs"]}
    op = m["op"]
    fit = op in ("FIT", "PARTIAL_FIT")
    args = ["(m : %s)" % e["name"]]
    x_arg = y_arg = w_arg = "Option.none"
    if "X" in names:
        if names["X"].get("optional"):
            args.append("(X : Option NDArray := Option.none)")
            x_arg = "X"
        else:
            args.append("(X : NDArray)")
            x_arg = "(Option.some X)"
    if "y" in names:
        if names["y"].get("optional"):
            args.append("(y : Option NDArray := Option.none)")
            y_arg = "y"
        else:
            args.append("(y : NDArray)")
            y_arg = "(Option.some y)"
    if "sample_weight" in names and (fit or op == "SCORE"):
        args.append("(sampleWeight : Option NDArray := Option.none)")
        w_arg = "sampleWeight"
    given = []
    for n in ("exog", "lengths", "classes"):
        if n in names:
            if n == "exog":
                args.append("(exog : Option NDArray := Option.none)")
                given.append('("exog", Runtime.opt exog)')
            else:
                # (audit w660a: the binder of `method_binder_map`, the core name unless it was escaped)
                c = ident(binder(m, "input", n))
                args.append("(%s : Arg := .unset)" % c)
                given.append('("%s", %s)' % (n, c))
    for n in scalar_inputs(m):
        # a scalar argument (steps / h / start / end) travels as a keyword by name
        c = ident(binder(m, "input", n))
        args.append("(%s : Arg := .unset)" % c)
        given.append("(%s, %s)" % (lean_string(n), c))
    arrays_kw = block_keywords(m)
    for q in m["params"]:
        c = ident(binder(m, "param", q["name"]))
        if q["array_block"]:
            # a keyword array (eval_set: each (X_val, y_val) pair's arrays in order): the rich call's block
            args.append("(%s : Array NDArray := #[])" % c)
            continue
        args.append("(%s : Arg := .unset)" % c)
        given.append("(%s, %s)" % (lean_string(q["name"]), c))
    args.append("(kwargs : Kwargs := #[])")
    kw = "(Runtime.given #[%s] kwargs)" % ", ".join(given) if given else "kwargs"
    # audit w481a: a method that keeps a sparse X's form (C60 "output" "same" / "csr") marks its slot with
    # ML_SLOT_SPARSE_SAME (lean/c/mojolearn_lean.c): a sparse X is then answered as the CSR NDArray from a RESULT, a fit
    # output too, as every other adapter answers it; a dense X is unchanged. The plain call only (the rich call's slot is
    # never marked)
    cslot = slot | 0x80000000 if m.get("sparse_output") in ("same", "csr") else slot
    call = "Runtime.call m.model %d %s %s %s %s %s" % (cslot, lean_string(m["name"]), x_arg, y_arg, w_arg, kw)
    if arrays_kw:
        blk = " ++ ".join("Runtime.blockMany %s %s" % (lean_string(q["name"]), ident(binder(m, "param", q["name"])))
                          for q in arrays_kw)
        rich = "Runtime.callRich m.model %d %s %s %s %s 0 #[] %s blk_ %s" % (
            slot, lean_string(m["name"]), x_arg, y_arg, w_arg, kw, rich_outputs_literal(m))
        call = "(let blk_ := %s; if blk_.isEmpty then %s else %s)" % (blk, call, rich)
    # (Deleted, lane mlb-fix: the label-set branch of this plain form (9 lines); a label-set method is rich in the plan
    # and is `label_sets_text`)
    form = m["output_form"]
    pre = []
    if m["protocol"] == "len":
        return [doc("Python's `len(%s)`: the number of items." % e["name"]),
                # (lane w660: the protocol's Lean name, `size` unless `taken_name` escaped it)
                "def %s %s : IO Nat := do" % (m["lean_name"], " ".join(args))] + pre + [
                "  return (← (← %s).toFloat).toUInt64.toNat" % call]
    # (audit adopt-jl-lean, core-forms B2: a fit that returns Python's result object (STL.fit's DecomposeResult, plan
    # `result_object_attributes`) answers it: `IO Value`, the fields by Python name and "@result_class", as the C file's
    # fit reads the call's RESULT; every other fit without output answers nothing, as before)
    # (lane w620c: another operation answering the model, Python's `return self`, takes this form too)
    if form == "self" and not m["fit_output"] and len(m["outputs"]) <= 1 and not m["result_object_attributes"]:
        return [method_doc(e, m),
                "def %s %s : IO Unit := do" % (m["lean_name"], " ".join(args))] + pre + [
                "  let _ ← %s" % call]
    # (lane adapters-thin: a list-form method (plan `list_form`) is the plain call: the core answers one array for one
    # output, else THE LIST FORM, which Runtime.call answers as a Value.list; a method output is the core's answer)
    if pre:
        return [method_doc(e, m),
                "def %s %s : IO Value := do" % (m["lean_name"], " ".join(args))] + pre + ["  %s" % call]
    return [method_doc(e, m),
            "def %s %s : IO Value :=" % (m["lean_name"], " ".join(args)),
            "  %s" % call]


# (Deleted, lane runtime-decisions: `exog_lines`, the Runtime.exogFrom line of wiring-core's "exog_rows"; the core takes
# exog in any rank, so the template sends it as given.)


def rich_outputs_literal(m):
    """The outputs of a rich call as (name, kind word) (Runtime.callRich): a method of no listed output answers its one
    output named as the method."""
    listed = m["outputs"] or m["form_outputs"]
    words = []
    for o in listed:
        kind = o["kind_word"]
        if kind not in RICH_KIND_CODES:
            raise Refused("an output of kind %s, which the rich call does not receive" % kind)
        word = RICH_KIND_CODES[kind] + (16 if o.get("when") or o.get("absent_is_none") else 0)
        words.append("(%s, %d)" % (lean_string(o["name"]), word))
    return "#[%s]" % ", ".join(words)


def rich_binder_order(m, binders):
    """adapters5 (adapters4 "Not done": Lean's method argument order made the common one): a rich method's binders
    (after `m`) in THE RICH CALL'S POSITIONAL SLOTS (plan "rich_positional_order", the order Julia, R and MATLAB fill
    unnamed arguments in: an admit method's Python order, else Python's positions). X, y, sampleWeight and the
    variadic arrays (Julia's and R's trailing positional items) that the order does not name stay first; every other
    binder the order does not name (a keyword-only one) keeps its place after the ordered ones. The binders stay named,
    so a call by name is unchanged."""
    pos = {}
    for k, n in enumerate(m["rich_positional_order"]):
        # (audit w660a: the binder `method_binder_map` gave the name, so an escaped one keeps its position)
        pos.setdefault(n if n in ("X", "y") else ident(binder_any(m, n)), k)
    # (lane w929: the list of a named block that also declares arrays, a dict param's entries, follows those arrays:
    # `m.fit XTrain yTrain`, as the other languages; first, it took the place of X_train)
    listed_first = not (m["arrays_named"] and any(not a["variadic"] for a in m["arrays"]))
    first = {"X", "y", "sampleWeight"} | {ident(binder(m, "array", a["name"])) for a in m["arrays"]
                                          if a["variadic"] and listed_first}

    def key(item):
        k, text = item
        name = text[1:].split(" :", 1)[0]
        if name in pos:
            return (1, pos[name], k)
        return (0 if name in first else 2, 0, k)

    return [t for _, t in sorted(enumerate(binders), key=key)]


def rich_method_text(e, m, slot):
    """A method of the neural surface's typed forms: its inputs (X in its form, y, sample weights), its arrays in the
    declared order (each NDArray; an optional one an Option; a variadic one an Array, of (name, NDArray) pairs where the
    method's arrays are named), its keywords (Args), ONE Runtime.callRich with the block laid out in the declared order
    (the model's kept arrays where an array is declared "held") and the outputs' kind words."""
    if m["label_sets"]:
        return label_sets_text(e, m, slot)
    if m["calls_functions"]:
        # lane w885: a function of the library runs in a session when it is given one of its tensors (Runtime.function,
        # which makes the call by this method's name); a call with no tensor is told the session by this keyword
        return ["/-- This session as a keyword of a function that is given no tensor of it: `Signal.butter 4 0.6 (kwargs := "
                "s.here)`. A function given one of its tensors, `Fft.rfft x`, runs here with nothing said. -/",
                "def here (m : %s) : Kwargs := #[(\"@session\", .tensor m.model 0)]" % e["name"]]
    names = {i["name"]: i for i in m["inputs"]}
    args = ["(m : %s)" % e["name"]]
    # (lane thin4-g3: a ragged X is form 3 whatever its items' dtype; the core checks each item's in its words)
    x_form = X_FORM_RAGGED if m["ragged"] else X_FORM_ANY
    x_arg, x_items, y_arg, w_arg = "Option.none", "#[]", "Option.none", "Option.none"
    if "X" in names or m["x_dtype"] or m["ragged"]:
        if m["ragged"]:
            args.append("(X : Array NDArray)")
            x_items = "X"
        elif names.get("X", {}).get("optional"):
            args.append("(X : Option NDArray := Option.none)")
            x_arg = "X"
        else:
            args.append("(X : NDArray)")
            x_arg = "(Option.some X)"
    if "y" in names and not m["ragged"]:
        args.append("(y : Option NDArray := Option.none)")
        y_arg = "y"
    if "sample_weight" in names:
        args.append("(sampleWeight : Option NDArray := Option.none)")
        w_arg = "sampleWeight"
    blocks, held = [], False
    held_by = []  # adapters4 (genfix4 G4-2): the params whose model's held arrays a block entry passes
    holds = None  # lane w667: the argument whose arrays the call adds to the held ones
    named = m["arrays_named"]
    for a in m["arrays"]:
        key = lean_string(a["name"])
        if a["held"]:
            blocks.append("Runtime.blockMany %s held_" % key)
            held = True
            continue
        if a["held_by"] and not named:
            # adapters4 (genfix4 G4-2, plan "held_by"): the held arrays of the model given as that param
            pname = camel(a["held_by"])
            local = "heldBy%s%s_" % (pname[:1].upper(), pname[1:])
            blocks.append("Runtime.blockMany %s %s" % (key, local))
            held_by.append((local, ident(binder(m, "param", a["held_by"]))))
            continue
        c = ident(binder(m, "array", a["name"]))
        if named and a["variadic"]:
            # lane w929 (as C++ / Rust / Go / Mojo and Python's _dict_of_block): only a LIST of a named block is named by
            # the caller; a declared array of it (the conformal X_train / y_train, MoEBlock's router) is ONE NDArray sent
            # under its core name by the branches below, an optional one an Option sent when given. Each was a list of
            # pairs too, so the caller had to write the core's name again and a required one could be left out unseen
            args.append("(%s : Array (String × NDArray) := #[])" % c)
            blocks.append("Runtime.blockNamed %s" % c)
        elif a["variadic"]:
            args.append("(%s : Array NDArray := #[])" % c)
            blocks.append("Runtime.blockMany %s %s" % (key, c))
            if a.get("holds"):
                holds = c  # lane w667 (plan "holds"): kept with the model's held arrays after the call
        elif a["optional"]:
            args.append("(%s : Option NDArray := Option.none)" % c)
            blocks.append("Runtime.blockOpt %s %s" % (key, c))
        else:
            args.append("(%s : NDArray)" % c)
            blocks.append("Runtime.blockOne %s %s" % (key, c))
    if named and not m["arrays"]:
        # lane w929: a named block that declares no array (a layer's or an optimizer's load_state_dict) is wholly the
        # caller's: its arrays by name. No argument took them, so the call could only be refused
        c = ident(taken_name("arrays", {"m", "kwargs", "blk_", "held_"} | set(method_binders(m))))
        args.append("(%s : Array (String × NDArray) := #[])" % c)
        blocks.append("Runtime.blockNamed %s" % c)
    given = []
    for n in [n for n in names if n in plan.KEYWORD_INPUTS] + scalar_inputs(m):
        c = ident(binder(m, "input", n))
        if n == "exog":
            args.append("(exog : Option NDArray := Option.none)")
            given.append('("exog", Runtime.opt exog)')
        else:
            args.append("(%s : Arg := .unset)" % c)
            given.append("(%s, %s)" % (lean_string(n), c))
    for q in m["params"]:
        c = ident(binder(m, "param", q["name"]))
        args.append("(%s : Arg := .unset)" % c)
        given.append("(%s, %s)" % (lean_string(q["name"]), c))
    args = ["(m : %s)" % e["name"]] + rich_binder_order(m, args[1:])
    args.append("(kwargs : Kwargs := #[])")
    kw = "(Runtime.given #[%s] kwargs)" % ", ".join(given) if given else "kwargs"
    block = " ++ ".join(blocks) if blocks else "#[]"
    call = "Runtime.callRich m.model %d %s %s %s %s %d %s %s (%s) %s" % (
        slot, lean_string(m["name"]), x_arg, y_arg, w_arg, x_form, x_items, kw, block, rich_outputs_literal(m))
    body = ["  let held_ ← Runtime.held m.model"] if held else []
    body += ["  let %s ← Runtime.heldOf %s" % (local, arg) for local, arg in held_by]
    if m["protocol"] == "len":
        return [doc("Python's `len(%s)`: the number of items." % e["name"]),
                "def %s %s : IO Nat := do" % (m["lean_name"], " ".join(args))] + body + [
                "  return (← (← %s).toFloat).toUInt64.toNat" % call]
    if holds is not None:
        # lane w667: the added arrays kept with the held ones once the call succeeded (a refusal throws first)
        return [method_doc(e, m),
                "def %s %s : IO Value := do" % (m["lean_name"], " ".join(args))] + body + [
                "  let r_ ← %s" % call, "  Runtime.holdMore m.model %s" % holds, "  return r_"]
    return [method_doc(e, m),
            "def %s %s : IO Value := do" % (m["lean_name"], " ".join(args))] + body + ["  %s" % call]


def construction_lines(e, struct, fn, entry, ret, what, fn_doc=None):
    """A construction's `Params` structure (`struct`), its `toArgs`, and its constructor `fn` returning `ret`: ONE
    Runtime.constructWith of `entry` with the construction's forms laid out (the manifest says which): a
    "construct_with" param's named arrays and a dict-delivered param's arrays in the block, the kept arrays ("held"),
    a fit-on-construction input, a param grid / JSON-text param as one nested value. A class of none
    of them is made with Runtime.construct (the same entry)."""
    params = e["params"]
    named_p = named_arrays_param(e)
    held_p, lift = held_param(e)
    delivered = [params[d["param_index"]] for d in e["dict_delivered"]]
    special = [x for x in [named_p, held_p] + delivered if x is not None]
    plain = [p for p in params if p not in special]
    ci = e["construct_input"]
    out = [doc("The parameters of `%s` (Python's names in lowerCamelCase); a field left `.unset` takes the default "
               "shown." % what)]
    if params:
        out.append("structure %s where" % struct)
        for p in params:
            out.append("  " + param_doc(p))
            if p is named_p:
                out.append("  %s : Array (String × NDArray) := #[]" % ident(camel(p["name"])))
            else:
                out.append("  %s : Arg := .unset" % ident(camel(p["name"])))
    else:
        out.append("structure %s" % struct)
    out.append("")
    out.append(doc("The parameters as named values, by their Python names (an `.unset` one is not sent)."))
    out.append("def %s.toArgs (%s : %s) : Array (String × Arg) :=" % (struct, "p" if plain else "_", struct))
    out.append("  #[%s]" % ", ".join("(%s, %s)" % (lean_string(p["name"]), (
        "Runtime.asTree p.%s" if tree_param(p) else "p.%s") % ident(camel(p["name"]))) for p in plain))
    out.append("")
    head = ""
    data_arg = "Option.none"
    blocks = []
    if ci == "data":
        out.append(doc("A `%s` made from `data` (fitted at construction, as Python's `%s(data, ...)`), with its "
                       "parameters (and `kwargs`, by Python name)." % (what, what)))
        head = "(data : NDArray) "
        data_arg = "(Option.some data)"
    elif ci:
        c = ident(camel(ci))
        if c in ("p", "kwargs"):
            raise Refused("its input %s meets the constructor's own argument" % ci)
        out.append(doc("A `%s` made from `%s` (the items its fit reads, fitted at construction), with its parameters "
                       "(and `kwargs`, by Python name)." % (what, c)))
        head = "(%s : Array NDArray) " % c
        blocks.append("Runtime.blockMany %s %s" % (lean_string(ci), c))
    elif (fn == "new" and struct == "Params" and entry == ret and fn_doc is None and named_p is None and held_p is None
          and not delivered):
        # lane thin4-g3 (docs-once): the plain construction (Runtime.construct of the class's own name) is ONE macro
        # line (Mojolearn/Runtime.lean `mojolearn_new`): the same name, signature and doc (the macro splices the class
        # name into it, lane thin5-g3: "A new `<Name>` from its parameters ...", as this template wrote it)
        out.append("mojolearn_new %s %s" % (ret, lean_string(entry)))
        out.append("")
        return out
    else:
        out.append(doc(fn_doc or "A new `%s` from its parameters (and `kwargs`, by Python name)." % what))
    if named_p is not None:
        blocks.append("Runtime.blockNamed p.%s" % ident(camel(named_p["name"])))
    lets, extra = [], []
    for k, p in enumerate(delivered):
        lets.append("  let (d%d_, b%d_) := Runtime.delivered %s p.%s" % (k, k, lean_string(p["name"]),
                                                                        ident(camel(p["name"]))))
        extra.append("(%s, d%d_)" % (lean_string(p["name"]), k))
        blocks.append("b%d_" % k)
    args = "(p.toArgs ++ #[%s])" % ", ".join(extra) if extra else "p.toArgs"
    # (lane adapters-thin, row 9: every construction array is lent by the C file; the "lent" params list is gone)
    out.append("def %s %s(p : %s := {}) (kwargs : Kwargs := #[]) : IO %s := do" % (fn, head, struct, ret))
    out += lets
    if not blocks and held_p is None:
        out.append("  return ⟨← Runtime.construct %s (Runtime.given %s kwargs) %s⟩" % (lean_string(entry), args,
                                                                                    data_arg))
    else:
        held_v = "(Runtime.argValue p.%s)" % ident(camel(held_p["name"])) if held_p is not None else ".none"
        out.append("  return ⟨← Runtime.constructWith %s (Runtime.given %s kwargs) %s (%s) %s %s %d⟩" % (
            lean_string(entry), args, data_arg, " ++ ".join(blocks) if blocks else "#[]", held_v,
            lean_string(held_p["name"] if held_p is not None else ""), 1 if lift else 0))
    if fn == "new" and entry == ret:
        # lane w897: as `mojolearn_new` writes it; what such a class is given beside its settings goes by name here
        out += ["", doc("The same class made in a `Session`, from the same parameters (what else it is made from by name in "
                        "`kwargs`): an estimator whose methods take and answer the session's tensors (`SessionEstimator`)."),
                "def newIn (session : Estimator) (p : %s := {}) (kwargs : Kwargs := #[]) : IO SessionEstimator :=" % struct,
                "  SessionEstimator.make session %s (Runtime.given p.toArgs kwargs)" % lean_string(entry)]
    out.append("")
    return out


def iterated_of(e, m):
    """(window method, total method, chunk) of a method answered lazily (thin-g3; the manifest's "iterated":
    {"window", "total", "chunk"}: LeavePOut.split over split_window, as python_template.py's generator and the C++ /
    Rust / Julia templates' windows), or None (no "iterated", a rich form, or its window / total method not offered in
    Lean: the method keeps its whole answer)."""
    return None if is_rich(m) else plan.iterated_of(m, {x["name"]: x for x in e["offered_methods"] if not is_rich(x)})


def iterated_text(e, m, lazy, slots):
    """The public method of an iterated answer (thin-g3): the method's own arguments, the total method's count read
    once with them (Python's `self.<total>(*args, **kwargs)`), and a `Runtime.Windows` whose window is ONE call of the
    window method (its X, `start` and `count`; slot resolved once like every generated slot). `for (train, test) in ←
    m.split X do` walks it, one (train, test) split of the core's at a time (lane thin3-g3). None when the method's call is not the plain form (it keeps its whole answer)."""
    window, total, chunk = lazy
    counted = method_text(e, dict(m, name=total["name"]), slots[total["name"]])
    if len(counted) != 3 or not counted[1].endswith(" : IO Value :="):
        return None
    head = counted[1][:-len(" : IO Value :=")]
    names = {i["name"]: i for i in m["inputs"]}
    x_arg = "Option.none" if "X" not in names else "X" if names["X"].get("optional") else "(Option.some X)"
    lines = [doc("Python's `%s.%s`, lazily: `for (train, test) in ← m.%s X do`, each one (train, test) split, read "
                 "from the core %d at a time (`%s`), the count read once (`%s`)." % (
                     e["name"], m["name"], m["lean_name"], chunk, window["name"], total["name"])),
             "%s : IO Runtime.Windows := do" % head,
             "  let total_ ← Runtime.countOf (← %s)" % counted[2].strip(),
             "  let window_ : Nat → Nat → IO Value := fun start_ size_ => Runtime.call m.model %d %s %s Option.none "
             "Option.none (Runtime.given #[(\"start\", Runtime.intArg start_), (\"count\", Runtime.intArg size_)] #[])"
             % (slots[window["name"]], lean_string(window["name"]), x_arg),
             "  return { window := window_, total := total_, chunk := %d }" % chunk]
    return lines


def for_in_lines(e, methods):
    """Lean's `for x in model do` where the manifest marks __len__ and __getitem__ (an index keyword first): each item
    is the core's answer of `get i` (a driver loop over the items, as Python's iteration by index)."""
    size = next((m for m in methods if m.get("protocol") == "len"), None)
    get = next((m for m in methods if m.get("protocol") == "getitem"), None)
    if size is None or get is None or input_names(get) or get.get("arrays") or not get.get("params"):
        return []
    name = e["name"]
    # (lane w660: the protocols' Lean names, `size` / `get` unless `taken_name` escaped one: the same text otherwise)
    sn, gn = size["lean_name"], get["lean_name"]
    return [doc("`for item in model do`: each item is `model.%s i`, i from 0 below `model.%s`." % (gn, sn)),
            "instance : ForIn IO %s Value where" % name,
            "  forIn g b f := do",
            "    let n ← g.%s" % sn,
            "    let mut acc := b",
            "    for i in [0:n] do  -- driver-loop: over the items",
            "      match ← f (← g.%s (Runtime.intArg i)) acc with" % gn,
            "      | .done a => return a",
            "      | .yield a => acc := a",
            "    return acc", ""]


def sequence_lean(e, methods):
    """lane w664a (the manifest's "sequence_of", plan `sequence_of`: Sequential.layers): Python's len(model) and
    model[i] in Lean's protocol names (PROTOCOL_NAMES: len -> size, getitem -> get, from 0), over that method's
    answer: the core's list, the RESULT's root, which the C file's one nested reader answers as a `Value.list`
    (Runtime.itemsOf takes its items). `size` counts them, `get i` answers item i as the core nested it (a layer's
    tuple, a `Value`). Each is one call of the method, as Python's len(model) is; nothing is counted or built here.
    Every other class: no line."""
    seq = e.get("sequence_of")
    m = next((m for m in methods if m["name"] == seq and not m.get("protocol") and not is_rich(m)
              and iterated_of(e, m) is None), None) if seq else None
    if m is None:
        return []
    # (lane w701: a core method or attribute named size / get is escaped, `own_definitions`; two protocols are not)
    if any(x.get("protocol") in ("len", "getitem") for x in methods):
        raise ValueError("lean_template: %s states sequence_of %s and a len / getitem method: both would be its "
                         "size / get" % (e["name"], seq))
    name, get = e["name"], m["lean_name"]
    return [doc("Python's `len(%s)`: the number of items `%s` answers (the core's list)." % (name, get)),
            "def size (m : %s) : IO Nat := do" % name,
            "  return (Runtime.itemsOf (← m.%s)).size" % get,
            "",
            doc("Python's `%s[i]`: item `i` (from 0) of `%s`'s answer, as the core nests it (a layer's tuple)." % (
                name, get)),
            "def get (m : %s) (i : Nat) : IO Value := do" % name,
            "  match (Runtime.itemsOf (← m.%s))[i]? with" % get,
            "  | some v => return v",
            "  | none => throw (IO.userError s!\"IndexError: index {i} is out of range\")",
            ""]


def varargs_lean(e, name):
    """lane w664 (the manifest's class-level "varargs", plan `varargs_param`: Sequential's `layers`): `of<Param>`,
    `Sequential.ofLayers #[l1, l2, l3] { numericMode := "identical" }`: an `Array Estimator` literal is Lean's idiom of
    the list (each model coerces to `Estimator`, the class's `Coe`), sent as the ONE estimator-list value the field
    sends (Runtime.itemsArg: the same C call, then `new`). `Sequential.mk` is the structure's own constructor (its
    `model` field), so the form takes the parameter's name. For a plain construction only (no data, held, delivered
    or named-array form); every other class: no line."""
    vp = e.get("varargs_param")
    if (vp is None or e.get("construct_input") or named_arrays_param(e) is not None or held_param(e)[0] is not None
            or e["dict_delivered"]):
        return []
    field = ident(camel(vp["name"]))
    fn = of_items_name(vp)  # (taken before the methods were named, `own_definitions`: no method has it)
    return [doc("A new `%s` with `%s` given as an array of models (Python's `%s(*%s)`; each coerces to `Estimator`), "
                "then its other parameters; one list, as the field sends it (leave that field unset). The models are "
                "declarations the core copies at construction." % (name, vp["name"], name, vp["name"])),
            "def %s (items : Array Estimator) (p : Params := {}) (kwargs : Kwargs := #[]) : IO %s := do" % (fn, name),
            "  new { p with %s := (← Runtime.itemsArg %s %s items p.%s) } kwargs" % (
                field, lean_string(e["name"]), lean_string(vp["name"]), field),
            ""]


def estimator_text(e, first_slot):
    """The estimator's Lean text and the next free slot."""
    name = e["name"]
    methods, attrs = e["offered_methods"], e["offered_attributes"]
    data = e.get("construct_input") == "data"
    summary = "Make it with `%s.new`%s." % (name, " from its data" if data else "")
    if methods:
        summary += " Methods: %s." % ", ".join("`%s`" % m["lean_name"] for m in methods)
    if attrs:
        summary += " Fitted attributes: %s." % ", ".join("`%s`" % a["lean_name"] for a in attrs)
    # lane thin4-g3 (docs-once): the class's structure, its `model` field (and that field's doc) and its coercion are
    # ONE macro line under the class doc (Mojolearn/Runtime.lean `mojolearn_model`): the same names and docs
    out = ["/-- %s\n\n%s -/" % (doc_text(e.get("doc") or name), doc_text(summary)),
           "mojolearn_model %s" % name, "",
           "namespace %s" % name, ""]
    out += construction_lines(e, "Params", "new", name, name, name)
    out += varargs_lean(e, name)
    slots = {m["name"]: first_slot + k for k, m in enumerate(methods)}
    slot = first_slot
    for m in methods:
        lazy = iterated_of(e, m)
        lines = iterated_text(e, m, lazy, slots) if lazy is not None else None
        if lines is None:
            lines = rich_method_text(e, m, slot) if is_rich(m) else method_text(e, m, slot)
        out += lines
        out.append("")
        slot += 1
    for a in attrs:
        shape = a.get("shape")
        out.append(doc("%s (Python's `%s`%s.)%s" % (
            a.get("doc") or "", a["name"], ", shape %s" % shape if shape else "",
            renamed_note(a["name"], a["lean_name"]))))
        # (lane adapters-thin, K4: a container attribute (plan "nested") is read as any attribute: the core presents it
        # as MOJOLEARN_PRESENT_RESULT and the C file's one nested reader answers it)
        # (lane adopt-jl-lean, core-forms B1: every attribute is ONE Runtime.attr, mojolearn_estimator_present: no
        # RESULT flag and no keyed read over two attributes, `keyed_states_read` deleted; a keyed state attribute is the
        # core's NAMED_STATES, read as fields by key)
        if a.get("dense"):
            # audit adopt-jl-lean (No refactor adds cost on a hot path): a dense array attribute (plan
            # `dense_attribute`) in ONE copy into its NDArray, c/mojolearn_lean.c `ml_lean_attribute_dense`
            out.append("def %s (m : %s) : IO Value := Runtime.attrDense m.model %s %d" % (
                a["lean_name"], name, lean_string(a["name"]), DENSE_DTYPE_WORDS[a["dense"]]))
        else:
            out.append("def %s (m : %s) : IO Value := Runtime.attr m.model %s" % (a["lean_name"], name,
                                                                              lean_string(a["name"])))
        out.append("")
    out += for_in_lines(e, methods)
    out += sequence_lean(e, methods)
    # thin-g3 (adapters-dedup Layer 2, the compact form): the scikit-learn methods every class declares (setParams ..
    # loadState; saveModel / loadModel where the model file serves the class) are ONE macro line each
    # (Mojolearn/Runtime.lean `mojolearn_common` / `mojolearn_model_file`): the same names, signatures and docs
    out += ["mojolearn_common %s %s" % (name, lean_string(name)), ""]
    if e["model_file_stated"] is not False:
        out += ["mojolearn_model_file %s %s" % (name, lean_string(name)), ""]
    out += ["end %s" % name, ""]
    return out, slot


def part_header(what):
    return ["-- SPDX-License-Identifier: Apache-2.0", HEAD, "-- %s" % what, REGEN, "import Mojolearn.Runtime", "",
            "namespace Mojolearn", ""]


#: the names of the runtime's SessionEstimator a method's name must not take (such a method is `call`ed by its name)
SESSION_ESTIMATOR_OWN = {"owner", "cls", "id", "mk", "ofParts", "make", "callIn", "makeIn", "tensor", "ask", "call", "attribute", "model", "rec",
                         "recOn", "casesOn", "noConfusion", "noConfusionType"}


def session_methods_lean(estimators):
    """lane w897: the methods of the library's classes as methods of an estimator of a session, by their references' names,
    each the one call of that name (Runtime.lean SessionEstimator.call); [] for a manifest without a Session."""
    if not any(m["calls_functions"] for e in estimators for m in e["methods"]):
        return []
    found = {}
    for e in estimators:
        for m in e["methods"]:
            if m.get("protocol") is None and not m["hidden"] and not m["calls_functions"] and not e.get("named_ctor"):
                try:
                    found.setdefault(def_name(camel(m["public"]), "the method"), m["public"])
                except Refused:
                    continue  # (a name Lean cannot hold: `call`ed by its name)
    out = ["namespace SessionEstimator", ""]
    for name, public in sorted(found.items()):
        if name not in SESSION_ESTIMATOR_OWN:
            out += [doc("Python's `%s` of the estimator's class, which the core says whether it has: `args` by position, "
                        "`kwargs` by Python name." % public),
                    "def %s (e : SessionEstimator) (args : Array Value := #[]) (kwargs : Kwargs := #[]) : IO Value :=" % name,
                    "  e.call %s args kwargs" % lean_string(public), ""]
    return out + ["end SessionEstimator", ""]


def constructors_text(estimators, eparts):
    """(Generated/Constructors.lean, left): every named constructor (C56) as a static constructor in its class's
    namespace (`BpeTokenizer.fromFiles`): its own `<Name>Params` and ONE construction by the entry's name
    ("BpeTokenizer.from_files"), wrapped as the class. A constructor of a class Lean does not offer, or whose name
    meets a name of the class's namespace, is left out with its reason."""
    classes = {e["name"]: e for e in estimators if not e.get("named_ctor")}
    out = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
           "-- The named constructors (C56), each a static constructor of its class.", REGEN, "import Mojolearn.Runtime"]
    out += ["import Mojolearn.Generated.%s" % m for m in eparts]
    out += ["", "namespace Mojolearn", ""]
    left = []
    for e in estimators:
        if not e.get("named_ctor"):
            continue
        cls, ctor = e["named_ctor"]
        c = classes.get(cls)
        if c is None:
            left.append((e["name"], None, "Lean: its class %s is not offered in Lean" % cls))
            continue
        fn = def_name(camel(ctor), "the constructor")   # (lane adapter-names: the name lean_offered checked)
        struct = fn[:1].upper() + fn[1:] + "Params"
        taken = c.setdefault("lean_taken", set())
        if fn in taken or struct in taken:
            left.append((e["name"], None, "Lean: the name %s is taken in %s's namespace" % (fn, cls)))
            continue
        taken.update((fn, struct))
        out += ["namespace %s" % cls, ""]
        out += construction_lines(e, struct, fn, e["name"], cls, "%s.%s" % (cls, ctor),
                                  fn_doc="%s (Python's `%s.%s`; its parameters and `kwargs` by Python name.)%s" % (
                                      e.get("doc") or "", cls, ctor, renamed_note(ctor, fn, shown=e["name"])))
        out += ["end %s" % cls, ""]
    out += session_methods_lean(estimators)
    out += ["end Mojolearn", ""]
    return "\n".join(out), left


def estimator_parts(estimators):
    """{module name: text} of the estimator parts, ESTIMATORS_PER_FILE each, slots numbered in manifest order."""
    estimators = [e for e in estimators if not e.get("named_ctor")]
    parts = {}
    slot = 0
    for k in range(0, len(estimators), ESTIMATORS_PER_FILE):
        out = part_header("The estimators %d .. %d of the offered ones (lean/Mojolearn/Generated.lean lists the rest)."
                          % (k, min(k + ESTIMATORS_PER_FILE, len(estimators)) - 1))
        for e in estimators[k:k + ESTIMATORS_PER_FILE]:
            text, slot = estimator_text(e, slot)
            out += text
        out += ["end Mojolearn", ""]
        parts["Estimators.Part%02d" % (k // ESTIMATORS_PER_FILE)] = "\n".join(out)
    return parts


# ---- the functions


def lean_functions(plans, namespaces, estimators):
    """(offered functions with their Lean names and arguments, left)."""
    out, left = [], []
    taken = {}   # namespace -> {name: what}
    top = set(RUNTIME_NAMES) | {e["name"] for e in estimators}
    for f in plan.plans_of(plans)["functions"]:
        path = f["path"] or f["name"]
        try:
            if f["c_pending"]:
                raise Refused("C path: %s" % f["c_pending"])
            # (lane adapters-thin, K5: the one argument sent as ONE TREE, plan `tree_filled`: (source, structure
            # param, items array list))
            filled = f["tree_filled"]
            if filled and not filled[2]:
                raise Refused("its TREE argument %s has no items array list" % filled[0])
            module = f["module"] or ""
            ns = namespaces.get(module, "") if module else ""
            if isinstance(ns, Refused):
                raise ns
            lname = def_name(camel(f["name"]), "the function")
            if not module and lname in top:
                raise Refused("the name %s is the runtime's or an estimator's" % lname)
            names = taken.setdefault(ns, {})
            if lname in names:
                raise Refused("the name %s is also %s's" % (lname, names[lname]))
            arrays = {a["name"]: a for a in f["arrays"]}
            params = {p["name"]: p for p in f["params"]}
            required = set(f["python_required"])
            sig, binders, notes = [], set(), []
            for s in f["signature"]:
                if filled and s["name"] == filled[0]:
                    # the one public argument the adapter fills the C-only arrays / param from (any value)
                    sig.append(("source", s["name"], "required", None))
                    continue
                if s["array"]:
                    a = arrays.get(s["name"])
                    if a is None or a["part_of"] or a["adapter_filled"]:
                        continue
                    if a.get("inplace") and a.get("optional"):
                        # lane w682b: an optional array the core writes in place (fft's / special's out=) is served
                        # by returning, as an out= value is (below): a Lean array is a value, never written in place
                        # (src/capi/tests/stand_in/language_facts.json "lean"); it was an argument, which the C file
                        # lent and the core wrote
                        notes.append((path, a["name"], "LEFT: %s= (an array written in place): a Lean array is a "
                                      "value; the output is returned" % a["name"]))
                        continue
                    if a.get("inplace") and a["list"] and a["named"]:
                        raise Refused("a named list the core writes in place (%s) has no Lean form" % a["name"])
                    # (lane w779, griddata's xi: "points", one array or its coordinates, Runtime.lean `Points`)
                    kind = ("named" if a["named"] else "points" if a.get("or_array") else "list") if a["list"] else (
                        "required" if (not a["optional"] and not a["none_positional"]) or
                        s["name"] in required else "optional")
                    sig.append(("array", a["name"], kind, a))
                else:
                    p = params.get(s["name"])
                    if p is None or p["adapter_filled"]:
                        continue
                    if p["dst_of"]:
                        # served by returning: a Lean array is a value, so the output is the answer (lean/README.md)
                        continue
                    sig.append(("param", p["name"], "required" if p["required"] or s["name"] in required
                                else "optional", p))
            if filled and not any(w == "source" for w, _, _, _ in sig):
                raise Refused("its filled argument %s is not in its signature" % filled[0])
            # lane forms-b (parity-large-a W-b, the manifest's "part_of"): a whole argument Python also takes as a
            # record (read_smiles' result) gets `<whole>Parts`, the record's C-only parts by name (Runtime.parts)
            wholes = []
            for a in f["arrays"]:
                if a["part_of"] and a["part_of"] not in wholes:
                    wholes.append(a["part_of"])
            for w in wholes:
                sig.append(("parts", w + "_parts", "optional",
                            [a["name"] for a in f["arrays"] if a["part_of"] == w]))
            for _, pname, _, _ in sig:
                c = camel(pname)
                if c in binders:
                    raise Refused("two arguments are %s in Lean" % c)
                binders.add(c)
        except Refused as r:
            left.append((path, None, str(r) if str(r).startswith("C path") else "Lean: %s" % r))
            continue
        names[lname] = path
        left += notes
        out.append(dict(f, lean_namespace=ns, lean_name=lname, lean_signature=sig, lean_filled=filled))
    return beside_types(out), left


def beside_types(functions):
    """Lane w1338: `functions`, each whose Lean name is also a type's of its namespace with the name that `taken_name` gives it.
    Lean has one space of names for types and definitions, a private one too, and lowerCamelCase gives a function the very name
    of a class that begins with a small letter (the body q_expected_improvement of BoTorch's qExpectedImprovement). The type
    keeps the name: it is the reference's own."""
    object_names_set(functions)
    types, names = {}, {}
    for o in plan.objects(functions):
        if not o["same_name"]:  # (a function that answers an object has no type of its own)
            types.setdefault(o["kind"]["methods"][0]["function"]["lean_namespace"], set()).add(object_ident(o["name"]))
    for f in functions:
        names.setdefault(f["lean_namespace"], set()).add(f["lean_name"])
    out = []
    for f in functions:
        space = f["lean_namespace"]
        if f["lean_name"] in types.get(space, ()):
            f = dict(f, lean_name=taken_name(f["lean_name"], types[space] | names[space]))
            names[space].add(f["lean_name"])
        out.append(f)
    return out


# (Deleted, lane thin3-g3: text_forms_literal, a function's text outputs as Runtime.textForms words; the core answers
# them in their form.)


def function_text(f, slot, answers=None):
    """A function's def. lane w779: `answers`, (a structure, the lines that make it of `answer`) of a function that answers
    an object (`objects_text`: make_interp_spline's BSpline)."""
    args, arrays, values = [], [], []
    shown = []
    source = None
    # lane w682b: an array the core WRITES (the schema's "inplace": nn.init's tensor, clip_grad_norm_'s grads) goes as
    # a FRESH copy (Runtime.lean NDArray.fresh): a Lean array is a value and may be shared, so the caller's is never
    # written. One read then written ("inplace" without "overwrite") is bound once (`lets`) and returned after the
    # outputs under its name (`written`, Runtime.withWritten); an overwrite one's values are the function's output
    lets, written = [], []
    for what, pname, kind, spec in f["lean_signature"]:
        c = ident(camel(pname))
        src = c  # the array's expression in the call (its binder `c`, or its fresh copy)
        if what == "array" and spec.get("inplace"):
            fresh = ("%s.map NDArray.fresh" if kind == "list" else "NDArray.fresh %s") % c
            if spec.get("overwrite"):
                src = "(%s)" % fresh
            else:
                lets.append("  let %s' := %s" % (c, fresh))
                written.append((pname, kind, c + "'"))
                src = c + "'"
        if what == "source":
            args.append("(%s : Value)" % c)
            source = c
            shown.append("`%s` (any value: none, a bool, an int, a float, a text, bytes, a list, a map, a record, "
                         "arrays inside)" % camel(pname))
            continue
        if what == "parts":
            # lane forms-b: the whole argument's record as its named parts (Runtime.parts)
            args.append("(%s : Array (String × NDArray) := #[])" % c)
            arrays.append(("parts", pname, c))
            shown.append("`%s` (the record of %s's parts by name: %s)" % (
                camel(pname), camel(pname[:-len("_parts")]), ", ".join(spec)))
            continue
        if what == "array":
            dt = "/".join(spec.get("dtypes") or [])
            if kind == "named":
                # an optional named list (cross_vendor.state_hash's `state`, 2026-12-21: given, or the trainer is)
                # defaults to no items, so the call without it is offered as in every other language
                args.append("(%s : Array (String × NDArray)%s)" % (c, " := #[]" if spec.get("optional") else ""))
                arrays.append(("named", pname, c))
                shown.append("`%s` (named arrays, %s)" % (camel(pname), dt))
            elif kind == "points":
                args.append("(%s : Points)" % c)
                arrays.append(("list", pname, "%s.arrays" % c))
                shown.append("`%s` (one array or `#[x, y]`, a coordinate array per dimension, %s)" % (camel(pname), dt))
            elif kind == "list":
                args.append("(%s : Array NDArray)" % c)
                arrays.append(("list", pname, src))
                shown.append("`%s` (a list of arrays, %s%s)" % (camel(pname), dt, written_note(spec)))
            elif kind == "required":
                args.append("(%s : NDArray)" % c)
                arrays.append(("one", pname, "(Option.some %s)" % src))
                shown.append("`%s` (%s%s)" % (camel(pname), dt, written_note(spec)))
            else:
                args.append("(%s : Option NDArray := Option.none)" % c)
                arrays.append(("optional", pname, c))
                shown.append("`%s` (%s, optional)" % (camel(pname), dt))
        else:
            own = plan.own_language(spec, LANG)
            left = " := .given (.text %s)" % lean_string(own) if own else " := .unset"
            args.append("(%s : Arg%s)" % (c, "" if kind == "required" else left))
            values.append("(%s, %s)" % (lean_string(pname), c))
    args.append("(kwargs : Kwargs := #[])")
    # Required inputs share one literal. An omitted optional input takes no slot in
    # the core's sizing array; an explicit None list item still takes its own slot.
    first_optional = next((i for i, item in enumerate(arrays) if item[0] == "optional"), len(arrays))
    singles = "#[%s]" % ", ".join("(%s, %s)" % (lean_string(n), e) for k, n, e in arrays[:first_optional]
                                  if k == "one")
    for kind, name, expr in arrays[first_optional:]:
        if kind == "optional":
            singles = "Runtime.pushOptionalArray (%s) %s %s" % (singles, lean_string(name), expr)
        elif kind == "one":
            singles = "(%s).push (%s, %s)" % (singles, lean_string(name), expr)
    lists = ["%s.map (fun a => (%s, Option.some a))" % (e, lean_string(n)) for k, n, e in arrays if k == "list"]
    lists += ["Runtime.listNamed %s %s" % (lean_string(n), e) for k, n, e in arrays if k == "named"]
    lists += ["Runtime.parts %s" % e for k, n, e in arrays if k == "parts"]
    arr = " ++ ".join([singles] + lists) if lists else singles
    kw = "(Runtime.given #[%s] kwargs)" % ", ".join(values) if values else "kwargs"
    outs = [o["name"] for o in f.get("outputs") or [] if o["name"] not in (f.get("sizes_outputs") or [])]
    text = f.get("doc") or f["path"]
    if shown:
        text += " Arrays: %s." % ", ".join(shown)
    text += " Python's `%s`; returns its output%s.%s" % (
        f["path"], " (several: `Value.fields` by name: %s)" % ", ".join(outs) if len(outs) > 1 else "",
        renamed_note(f["name"], f["lean_name"], shown=f["path"]))   # (lane adapter-names: a renamed function)
    if any(pname == "kwargs" for _what, pname, _kind, _spec in f["lean_signature"]):
        text += " Its argument `kwargs_` is Python's `kwargs`; `kwargs` here gives any argument by its Python name."
    # (lane w846) its arrays', keywords' and outputs' own texts, as a method's
    text += method_values_doc(dict(f, outputs=[o for o in f.get("outputs") or [] if o["name"] in outs]))
    # lane last-g3 (core11's output keys, answered by the core; the C file's one nested reader reads them): an output
    # of one item per array given (resample(*arrays)) is that array itself for one array, a `Value.list` for several;
    # a digest output is the core's digest text of the outputs it lists
    for o in f.get("outputs") or []:
        if o.get("one_item_itself"):
            text += " `%s`: one array given, that array itself; several, a `Value.list` of arrays." % o["name"]
        if o.get("digest"):
            text += " `%s`: the digest text (`Value.text`) of %s." % (o["name"], ", ".join(o["digest"]))
    if f.get("lean_filled"):
        # lane adapters-thin (K5): the value as ONE TREE under the structure param, its arrays the items list
        src, structure, items = f["lean_filled"]
        call = "Runtime.functionFilled %d %s %s %s %s %s %s" % (
            slot, lean_string(f["path"]), lean_string(src), lean_string(items), lean_string(structure),
            source, kw)
    else:
        # (lane w630a: no Runtime.functionShaped, genfix4 G4-1's one RESULT field per key, deleted with read_h5ad's
        # `elements`; lane behind-c-b, E4: no `follows` word, mojolearn_function_call_form answers it)
        call = "Runtime.function %d %s (%s) %s" % (slot, lean_string(f["path"]), arr, kw)
        if f["numbers"]:
            # the named values the core takes among the arrays (plan.numbers_named: an orbit's mu), one `Arg` for both forms
            call = "Runtime.functionNumbers %d %s (%s) #[%s] %s" % (
                slot, lean_string(f["path"]), arr, ", ".join(map(lean_string, f["numbers"])), kw)
            text += " %s: one number, or an `NDArray`." % ", ".join("`%s`" % camel(n) for n in f["numbers"])
    if answers is not None:
        return [doc(text + " They are held by the `%s` it returns." % answers[0]),
                "def %s %s : IO %s := do" % (f["lean_name"], " ".join(args), answers[0]),
                "  let answer ← %s" % call] + answers[1] + [""]
    one = one_state(f)
    if one is not None:
        # audit w632a (read_h5ad's adata, import_model's program, importers.onnx.read's graph): ONE new state is the
        # caller's model of the output's declared class, as Python returns it (`let d ← readH5ad path; d.get ...`); a
        # list of one was not. Runtime.oneState adopts it once per call (no data copied); its finalizer frees it
        cls, out_name = one
        taken = "Runtime.oneState %s (← %s)" % (lean_string(f["path"]), call)
        text += " Returns its new `%s` as a `%s`." % (out_name, cls or "Estimator")
        return [doc(text),
                "def %s %s : IO %s := do" % (f["lean_name"], " ".join(args),
                                             "Mojolearn.%s" % cls if cls else "Estimator"),
                "  %s" % ("return ⟨← %s⟩" % taken if cls else taken), ""]
    states = outputs_states(f)
    if states:
        # lane forms-b round 2 ("state_family" / "handle_family"): answered states as models that own them
        call = "(%s =<< %s)" % (states, call)
    # (Deleted, lane thin6-g3: the Runtime.boolsOf wrap of plan "bool_outputs". The core answers a scalar flag output as
    # MOJOLEARN_DTYPE_BOOL (thin6-core M3, mojolearn_function_outputs' dtype word), which the C file reads as Bool.)
    # (Deleted, lane thin5-g3: the Runtime.withoutOutputs wrap of a function with `sizes_outputs`. The core cuts an
    # output by its sizes output, answers it nested and leaves the sizes output out of the RESULT itself
    # (core/function_call.mojo `_nest_outputs`, its `drop` list), so there was nothing left to filter.)
    # (Deleted, lane thin3-g3: the Runtime.textForms wrap of a utf8 / json / bool U8 output; the core answers it as ONE
    # TEXT value or BOOL, thin2-core row 32)
    if written:
        # lane w682b: the copies the core wrote of the arrays it reads then writes, after the outputs by name
        # (Runtime.withWritten; `single` the one output's name of a one-output function, whose answer is that output)
        items = ", ".join("(%s, %s)" % (lean_string(n), ("Value.list (%s.map Value.array)" if k == "list"
                                                          else "Value.array %s") % e) for n, k, e in written)
        text += " The arrays written in place are copied first (a Lean array is a value) and returned after the " \
                "outputs: %s." % ", ".join("`%s`" % n for n, _k, _e in written)
        return [doc(text),
                "def %s %s : IO Value := do" % (f["lean_name"], " ".join(args))] + lets + [
                "  let v ← %s" % call,
                "  pure (Runtime.withWritten v %s #[%s])" % (lean_string(outs[0] if len(outs) == 1 else ""), items),
                ""]
    return [doc(text),
            "def %s %s : IO Value :=" % (f["lean_name"], " ".join(args)),
            "  %s" % call, ""]


def written_note(spec):
    """lane w682b: the doc words of an array the core writes (NDArray.fresh: a copy, the caller's never written)."""
    if not spec.get("inplace"):
        return ""
    if spec.get("overwrite"):
        return "; written as a fresh copy, its values returned"
    return "; a copy written, returned by name"


# (Deleted, lane adapters-thin K3: `outputs_shaping`, the Runtime.shapeOutputs cut / container table of a function's
# outputs. The core cuts a "split_by" output and lists a list / per-item output in "@nesting"; the C file reads it
# nested by the output's name.)


#: audit w632a: the classes the estimator parts write (`mojolearn_model`), filled by render: a function answering ONE
#: new state of one of them returns that class
CLASSES = set()


def one_state(f):
    """audit w632a: (its class or None, the output's name) when the function's one output is ONE new state (kind
    "state"); None for any other function. The class is the output's declared class (kind_name) when the estimator
    parts write it, else None: the generic `Estimator`."""
    one = plan.one_state(f)
    if one is None:
        return None
    cls = one.get("kind_name")
    return (cls if cls in CLASSES else None), one["name"]


def outputs_states(f):
    """Wrap newly owned state outputs. The result reader returns marked inputs as their original estimators."""
    # (lane thin3-g3, thin2-core rows 16-17: the core answers a state output as (family, handle) rows, plan
    # `state_rows_outputs`; no families output is named)
    rows = f["state_rows_outputs"] if "state_rows_outputs" in f else [
        o["name"] for o in f.get("outputs") or [] if isinstance(o.get("state_family"), str)]
    # lane w632 (a parity defect: read_h5ad's adata, import_model's program, importers.onnx.read's graph): a "state"
    # output is ONE state as the core's [family, handle] words, the one-row form of the rows; it was answered as those
    # two numbers, a value no method takes and no one frees. Now stateRows adopts it: the caller's model of the
    # state's own class (a list of one), as Python's object of that class; once per call, no copy of data
    rows = list(rows) + [o["name"] for o in f.get("outputs") or []
                         if o.get("kind") == "state" and o["name"] not in rows]
    states = [lean_string(n) for n in rows]
    # Preserve Runtime.functionStates' calling convention. The packed reader
    # has already resolved any borrowed model from the function's own Kwargs.
    handles = ['(%s, %d, "")' % (lean_string(o["name"]), int(o["handle_family"]))
               for o in f.get("outputs") or [] if "handle_family" in o]
    if not states and not handles:
        return None
    return "Runtime.functionStates (#[%s] : Array String) (#[%s] : Array (String × Int64 × String)) #[]" % (
        ", ".join(states), ", ".join(handles))


def frozen_text(functions, parts):
    """lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4; plan.frozen_modules): scipy.stats' frozen distributions as
    Lean structures, one file (Generated/Frozen.lean) importing the function parts: in each module's namespace
    `structure Frozen` whose fields are the binders the module's functions take after their first (the same names,
    types and defaults: `{ loc := some l, scale := some s }`, `{ df := d }` for stats.t) and one method per function,
    `Frozen.cdf (d : Frozen) (x : NDArray)`, the function called with the fields: the same call, so the same answer,
    bit for bit (`d.cdf x`). Nothing is checked or computed here. "" when no module has a frozen form."""
    frozen = plan.frozen_modules(functions)
    if not frozen:
        return ""
    out = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
           "-- The frozen distributions (scipy.stats.norm(loc, scale)): a structure of the held arguments per module, "
           "whose methods call the module's functions.", REGEN]
    out += ["import Mojolearn.Generated.%s" % p for p in parts] + [""]
    for module, (holds, fs) in frozen.items():
        ns = "Mojolearn" + ("." + fs[0]["lean_namespace"] if fs[0]["lean_namespace"] else "")
        fields, names = [], []
        for what, pname, kind, _spec in [s for s in fs[0]["lean_signature"] if s[1] in holds]:
            c = ident(camel(pname))
            if what == "array" and kind == "required":
                fields.append("  %s : NDArray" % c)
            elif what == "array" and kind not in ("named", "list"):
                fields.append("  %s : Option NDArray := Option.none" % c)
            elif what == "param":
                fields.append("  %s : Arg%s" % (c, "" if kind == "required" else " := .unset"))
            else:
                raise ValueError("lean_template: %s's frozen form holds %s (%s %s), which a field does not take" % (
                    module, pname, what, kind))
            names.append(c)
        for f in fs:
            if [ident(camel(s[1])) for s in f["lean_signature"] if s[1] in holds] != names:
                raise ValueError("lean_template: %s's functions do not take the same held arguments" % module)
        out += ["namespace %s" % ns, "",
                doc("The frozen form of `%s` (scipy.stats' frozen distribution): its fields are the arguments the "
                    "module's functions take after their first, and each method (%s) is the function of that name "
                    "called with them (the same call, so the same answer, bit for bit)." % (
                        module, ", ".join("`Frozen.%s`" % f["lean_name"] for f in fs))),
                "structure Frozen where"] + fields + ["  kwargs : Kwargs := #[]", ""]
        for f in fs:
            # lane w705b: the method's own arguments (none, one or several) as the function's binders, each argument at
            # its place in the function's order
            own, call = [], []
            for what, pname, kind, _spec in f["lean_signature"]:
                c = ident(camel(pname))
                if pname in holds:
                    call.append("d.%s" % c)
                    continue
                if what == "array" and kind == "required":
                    own.append(" (%s : NDArray)" % c)
                elif what == "array" and kind not in ("named", "list"):
                    own.append(" (%s : Option NDArray := Option.none)" % c)
                elif what == "param":
                    own.append(" (%s : Arg%s)" % (c, "" if kind == "required" else " := .unset"))
                else:
                    raise ValueError("lean_template: %s takes %s (%s %s), which a method of a frozen form does not" % (
                        f["path"], pname, what, kind))
                call.append(c)
            out += [doc("`%s` (Python's `%s`) with the held arguments." % (f["lean_name"], f["path"])),
                    "def Frozen.%s (d : Frozen)%s : IO Value :=" % (f["lean_name"], "".join(own)),
                    "  _root_.%s.%s %s" % (ns, f["lean_name"], " ".join(call + ["d.kwargs"])), ""]
        out += ["end %s" % ns, ""]
    return "\n".join(out)


def objects_text(functions, parts):
    """lane w779 (plan.objects): the objects that hold a fit (scipy.interpolate's classes) as Lean structures, one file
    (Generated/Objects.lean) importing the function parts: `let s ← Interpolate.CubicSpline.new x y (bcType := "natural")`
    calls the fit once and answers a `PPoly`, whose fields are what its functions take besides a method's own
    arguments; `s.call t`, `s.derivative` are each one call of a function with them (Mojolearn/Objects.lean reads the
    fit's answer). A row with its fit's own name (make_interp_spline) is that function's def, written here and not in its
    part, for it answers the object. "" when the schema has no object."""
    rows = plan.objects(functions)
    slots = {f["path"]: k for k, f in enumerate(functions)}  # (`function_parts`' numbers)
    object_names_set(functions)
    if not rows:
        return ""
    out = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
           "-- The objects that hold a fit (scipy.interpolate's classes): a structure of what each holds, whose methods "
           "call the functions.", REGEN, "import Mojolearn.Objects"]
    laws = plan.frozen_laws(functions)
    out += ["import Mojolearn.Generated.Frozen"] if laws else []
    out += ["import Mojolearn.Generated.%s" % p for p in parts] + [""]
    # the functions that are only a method's body (plan.method_bodies), private to this file: `call` names them by their
    # full names, which Lean resolves to a private def of the file it is in
    space = None
    bodies = plan.method_bodies(functions)
    for f in [f for f in functions if f["path"] in bodies]:
        ns = "Mojolearn" + ("." + f["lean_namespace"] if f["lean_namespace"] else "")
        if ns != space:
            out += (["end %s" % space, ""] if space else []) + ["namespace %s" % ns, ""]
            space = ns
        out += ["private " + line if line.startswith("def ") else line for line in function_text(f, slots[f["path"]])]
    out += ["end %s" % space, ""] if space else []

    def kinds(o):
        """The (what, kind) of every name of the object's functions, its fit's first; "required" for an argument of the
        constructor that a method cannot do without (plan.object_spec)."""
        found = {}
        for f in ([o["fit"]] if o["fit"] else []) + [m["function"] for m in o["kind"]["methods"]]:
            for what, pname, kind, _spec in f["lean_signature"]:
                found.setdefault(pname, (what, kind))
        for s in o["signature"]:
            is_array, spec = plan.object_spec(o, s["name"])
            what, kind = found[s["name"]]
            if kind not in ("list", "points", "named") and (not spec["optional"] if is_array else spec["required"]):
                found[s["name"]] = (what, "required")
        # (an output that no method takes, AAA's errors, ShortTimeFFT's delta_f: held to be read; lanes w809 and w813 each
        # wrote it, lane w809's form holds a number too)
        for k, number in o["keeps"]:
            found.setdefault(k, ("param", "optional") if number else ("array", "required"))
        return found

    def fitted(f, name, text, may_lack):
        """A held or own array, `text`, as function `f` takes its argument `name`: `may_lack` where `text` is an `Option`."""
        kind = next((s[2] for s in f["lean_signature"] if s[1] == name and s[0] == "array"), None)
        if kind is None or kind in ("list", "points", "named") or (kind == "required") != may_lack:
            return text
        return "← Held.heldArray %s %s %s" % (lean_string(f["path"]), lean_string(name), text) if may_lack else (
            "some %s" % text)

    def typed(what, kind, where):
        """(the Lean type, its default or "") of an argument."""
        if what == "param":
            return "Arg", "" if kind == "required" else " := .unset"
        if what == "array" and kind in ("required", "list", "points"):
            return {"required": "NDArray", "list": "Array NDArray", "points": "Points"}[kind], ""
        if what == "array" and kind != "named":
            return "Option NDArray", " := Option.none"
        raise ValueError("lean_template: %s takes a %s %s, which an object does not hold" % (where, what, kind))

    def binder(name, what, kind, where):
        return "(%s : %s%s)" % ((ident(camel(name)),) + typed(what, kind, where))

    def value(v):
        return ".given (.bool %s)" % ("true" if v else "false") if isinstance(v, bool) else \
            ".given (.int %s)" % ("(%d)" % v if v < 0 else v) if isinstance(v, int) else ".given (.text %s)" % lean_string(v)

    def call(f, given):
        """The call of `f` with each argument by its name."""
        ns = "Mojolearn" + ("." + f["lean_namespace"] if f["lean_namespace"] else "")
        return "_root_.%s.%s %s" % (ns, f["lean_name"], " ".join(
            "(%s := %s)" % (ident(camel(s[1])), given[s[1]]) for s in f["lean_signature"] if s[1] in given))

    def kept(what, keeps):
        return ["%s := ← Held.%s %s %s answer" % (ident(camel(k)), "number" if number else "array", lean_string(what),
                                                  lean_string(k)) for k, number in keeps]

    def form(o):
        """(the fields of the structure of an object with methods, those that are an `Option NDArray`, `kinds`, the arrays
        that its constructor requires and some method's answer lacks: a derivative's data)."""
        shapes = kinds(o)
        dropped = {n for m in o["kind"]["methods"] for n in m["drops"]}
        lacking = {n for n in dropped if shapes.get(n) == ("array", "required")}
        fields = list(dict.fromkeys(list(o["holds"]) + [k for k, _ in o["keeps"]] + [r["param"] for r in o["defaults"]]))
        lack = {n for n in fields if n in lacking or shapes[n][0] == "array" and shapes[n][1] not in (
            "required", "list", "points") and n not in [k for k, _ in o["keeps"]]}
        return fields, lack, shapes, lacking
    forms = {(o["module"], o["name"]): form(o) for o in rows if o["makes"] == o["name"]}

    def other_fields(o, m, me, sets):
        """The fields of the object of another class that method `m` answers (lane w809: StateSpace's to_tf, a solver's
        dense_output): the outputs kept, what `sets` says, and of the rest what this object holds under the same name."""
        own_fields, own_lack, _, _ = forms[(o["module"], o["name"])]
        fields, lack, shapes, _ = forms[(o["module"], m["answers"])]
        said = dict(s.split(" := ", 1) for s in kept(m["function"]["path"], m["keeps"]))
        told = dict(s.split(" := ", 1) for s in sets)
        made = []
        for name in fields:
            field, held = ident(camel(name)), "%s.%s" % (me, ident(camel(name)))
            if field in said:
                text = "some (%s)" % said[field] if name in lack else said[field]
            elif field in told:
                text = told[field]
            elif name not in own_fields:
                if name not in lack and shapes[name][0] == "array":
                    raise ValueError("lean_template: %s.%s answers a %s without its %s" % (
                        o["name"], m["name"], m["answers"], name))
                text = "Option.none" if name in lack else ".unset"
            elif name in own_lack and name not in lack:
                text = "← Held.heldArray %s %s %s" % (lean_string("%s.%s" % (o["module"], o["name"])), lean_string(name), held)
            else:
                text = "some %s" % held if name in lack and name not in own_lack else held
            made.append("%s := %s" % (field, text))
        return made
    current = None
    for o in sorted(rows, key=lambda o: (o["module"], o["makes"] != o["name"])):  # (a class before those that make it)
        path = "%s.%s" % (o["module"], o["name"])
        space = o["kind"]["methods"][0]["function"]["lean_namespace"]
        ns = "Mojolearn" + ("." + space if space else "")
        if ns != current:
            out += (["end %s" % current, ""] if current else []) + ["namespace %s" % ns, ""]
            current = ns
            # (every structure of a namespace before the defs: a method may answer a class whose row comes later)
            behind_structures = len(out)
        cls, made, shapes = object_ident(o["name"]), object_ident(o["makes"]), kinds(o)
        numbers = {k for k, number in o["keeps"] if number}
        # (an array that some method's answer does not have, a derivative's data, may lack in the structure)
        lacking = {n for n in {n for m in o["kind"]["methods"] for n in m["drops"]} if shapes.get(n) == ("array", "required")}
        if o["makes"] == o["name"]:
            fields, lack, _, _ = forms[(o["module"], o["name"])]
            called = any(m["name"] == "__call__" for m in o["kind"]["methods"])
            lines = [doc("%s Make it with `%s.new`%s." % (sentence_end(o["doc"]), cls,
                                                          "; `%s.call` gives its values" % cls if called else "")),
                     "structure %s where" % cls]
            for name in fields:
                what, kind = shapes[name]
                if any(name == k and not number for k, number in o["keeps"]):
                    what, kind = "array", "required"  # (an array the fit always answers)
                lines.append("  " + binder(name, what, "optional" if name in lacking else kind, path)[1:-1])
            out[behind_structures:behind_structures] = lines + [""]
            behind_structures += len(lines) + 1
        given = {n: fitted(o["fit"], n, ident(camel(n)), shapes[n][0] == "array" and shapes[n][1] not in (
            "required", "list", "points", "named")) for n in o["fit_takes"]}
        given = {n: "(%s)" % v if " " in v else v for n, v in given.items()}
        body = []
        if o["fit"]:
            body.append("  let answer ← %s" % call(o["fit"], given))
        rules = {}
        for r in o["defaults"]:
            rules.setdefault(r["param"], []).append(r)
        # (the arguments held as they are given, but for those a rule fills and those the fit answers)
        fields = []
        named = {s["name"] for s in o["signature"]}
        for name in dict.fromkeys(list(o["holds"]) + list(rules)):
            if name in [k for k, _ in o["keeps"]]:
                continue
            shown = ident(camel(name)) if name in named else ".unset"
            if name in lacking:
                shown = "some %s" % shown
            if name in rules:
                filled = ".unset"
                for r in reversed(rules[name]):
                    filled = "(if Held.says %s %s then %s else %s)" % (
                        ident(camel(r["when"][0])), lean_string(r["when"][1]), value(r["value"]), filled) \
                        if r["when"] else "(%s)" % value(r["value"])
                shown = "Held.over %s %s" % (shown, filled)
            fields.append("%s := %s" % (ident(camel(name)), shown))
        if o["same_name"]:
            out += function_text(o["fit"], slots[o["fit"]["path"]],
                                 (made, ["  return { %s }" % ", ".join(fields + kept(path, o["keeps"]))]))
            continue
        out += [doc("%s Python's `%s`." % (sentence_end(o["doc"]), path)),
                "def %s.new %s : IO %s := do" % (cls, " ".join(
                    binder(s["name"], *shapes[s["name"]], path) for s in o["signature"]), made)] + body + [
                "  return { %s }" % ", ".join(fields + kept(path, o["keeps"])), ""]
        if o["makes"] != o["name"]:
            continue
        for m in o["kind"]["methods"]:
            f = m["function"]
            shapes_f = {s[1]: (s[0], s[2]) for s in f["lean_signature"]}
            me = "self_" if any(a["name"] == "s" for a in m["own"]) else "s"  # (set_smoothing_factor's own s)
            given = {n: fitted(f, n, "%s.%s" % (me, ident(camel(n))), n in lack) for n in m["held"]}
            own, changed = [], []
            for a in m["own"]:
                shown = ident(camel(a["name"]))
                what, kind = shapes_f[a["argument"]]
                if a["required"] and kind not in ("list", "points", "named"):
                    kind = "required"
                own.append(" " + binder(a["name"], what, kind, f["path"]))
                if a["held"]:
                    shown = "Held.over %s %s.%s" % (shown, me, ident(camel(a["argument"])))
                if a["replaces"]:
                    changed.append("%s := %s" % (ident(camel(a["argument"])), shown))
                given[a["argument"]] = fitted(f, a["argument"], shown, False) if kind == "required" else shown
            for r in m["sets"] if not m["answers"] else ():  # (an own argument not given: derivative x is of order 1)
                given[r["param"]] = "Held.over %s (%s)" % (given[r["param"]], value(r["value"]))
            given = {n: "(%s)" % v if " " in v else v for n, v in given.items()}
            name = "call" if m["name"] == "__call__" else ident(camel(m["name"]))
            out += [doc("%s With what the object holds%s." % (
                        sentence_end(plan.body_doc(f["doc"])), ": the changed object" if m["in_place"] else "")),
                    "def %s.%s (%s : %s)%s : IO %s :=%s" % (cls, name, me, cls, "".join(own),
                                                            object_ident(m["answers"]) if m["answers"] else "Value",
                                                            " do" if m["answers"] or any("←" in v for v in given.values())
                                                            else "")]
            if not m["answers"]:
                out += ["  %s" % call(f, given), ""]
                continue
            sets = changed + ["%s := %s" % (ident(camel(n)), "Option.none" if n in lack else ".unset") for n in m["drops"]]
            for r in m["sets"]:
                field = ident(camel(r["param"]))
                sets.append("%s := %s" % (field, "if Held.says %s.%s %s then %s else %s.%s" % (
                    me, ident(camel(r["when"][0])), lean_string(r["when"][1]), value(r["value"]), me, field)
                    if r["when"] else value(r["value"])))
            out += ["  let answer ← %s" % call(f, given),
                    "  return { %s }" % ", ".join(other_fields(o, m, me, sets)) if m["answers"] != o["name"] else
                    "  return { %s with %s }" % (me, ", ".join(kept(f["path"], m["keeps"]) + sets)), ""]
        stands = plan.object_stands_for(o)
        # lane w813: where a function takes an array, the object is this one of its own ("stands_for"); a coercion is of a
        # field that is an array itself, never an `Option` of one (lane w823: the key is lane w805's objects' too)
        if stands and shapes.get(stands) == ("array", "required") and stands not in lacking:
            field = "s.%s" % ident(camel(stands))
            # (lane w1325: with what goes with it, `Buffer.held`)
            beside = plan.object_stands_with(o)
            arrays = ["(match s.%s with | some b => #[(%s, b)] | Option.none => #[])" % (ident(camel(h)), lean_string(n))
                      if h in lack else "#[(%s, s.%s)]" % (lean_string(n), ident(camel(h))) for n, h, _, _ in beside if h]
            words = ["(%s, %s)" % (lean_string(n), ".flag %s" % ("true" if v else "false") if isinstance(v, bool) else
                                   ".count (%d)" % v if isinstance(v, int) else ".word %s" % lean_string(v))
                     for n, h, _, v in beside if not h]
            if beside:
                field = "(%s.withHeld (%s) #[%s])" % (field, " ++ ".join(arrays) or "#[]", ", ".join(words))
            out += ["instance : Coe %s NDArray := ⟨fun s => %s⟩" % (cls, field),
                    "instance : Coe %s (Option NDArray) := ⟨fun s => some %s⟩" % (cls, field), ""]
        # lane w813: the reference's operators (StateSpace's), each its method: `let h ← a * b` (a change of sign is the
        # method alone: Lean's `-` answers no IO)
        forms_of = {"*": ("HMul", "hMul"), "+": ("HAdd", "hAdd"), "-": ("HSub", "hSub"), "/": ("HDiv", "hDiv")}
        # (`ways`, never `forms`: that name is the table of every object's fields above, which this loop, of lane w813,
        # overwrote in the merge with lane w809's table, so the object after StateSpace, ZoomFFT, found no entry)
        for symbol, ways in sorted((o["kind"].get("operators") or {}).items()):
            trait, verb = forms_of[symbol]
            if ways.get("object"):
                out += ["instance : %s %s %s (IO %s) where" % (trait, cls, cls, cls), "  %s a b := a.%s %s" % (
                    verb, ident(camel(ways["object"])), " ".join("(%s := b.%s)" % (ident(camel(to)), ident(camel(n)))
                                                                  for n, to in o["kind"]["operand"].items())), ""]
            if ways.get("value"):
                out += ["instance : %s %s NDArray (IO %s) where" % (trait, cls, cls),
                        "  %s a k := a.%s k" % (verb, ident(camel(ways["value"]))), ""]
            if ways.get("reflected"):
                out += ["instance : %s NDArray %s (IO %s) where" % (trait, cls, cls),
                        "  %s k a := a.%s k" % (verb, ident(camel(ways["reflected"]))), ""]
        # lane w1232a (the schema's "spellings"): `let c ← p[2]` and `let qr ← p / q`. Lean's == answers a Bool, no IO, and
        # an application no choice of its argument's type: `p.equal`, `p.compose`
        for symbol, ways in sorted((o["kind"].get("spellings") or {}).items()):
            if symbol == "[]":
                out += ["instance : GetElem %s Nat (IO Value) (fun _ _ => True) where" % cls,
                        "  getElem p k _ := p.%s (.given (.int (Int64.ofNat k)))" % ident(camel(ways["value"])), ""]
            elif symbol in forms_of:
                trait, verb = forms_of[symbol]
                out += ["instance : %s %s %s (IO Value) where" % (trait, cls, cls), "  %s a b := a.%s %s" % (
                    verb, ident(camel(ways["object"])), " ".join("(%s := b.%s)" % (ident(camel(to)), ident(camel(n)))
                                                                  for n, to in o["kind"]["operand"].items())), ""]
        if numbers - set(shapes):
            raise ValueError("lean_template: %s keeps %s, which no function takes" % (path, ", ".join(sorted(numbers))))
    out += ["end %s" % current, ""]
    for module, law in laws.items():
        # lane w805, SciPy's make_distribution(stats.gamma): the object of a frozen distribution, `d.law`
        o = law["object"]
        spaces = ["Mojolearn" + ("." + f["lean_namespace"] if f["lean_namespace"] else "") for f in (
            o["fit"], plan.frozen_modules(functions)[module][1][0])]
        forms = {s[1]: s[2] for s in plan.frozen_modules(functions)[module][1][0]["lean_signature"]}
        given = ["(%s := .given (.text %s))" % (ident(camel(law["text"])), lean_string(law["name"]))]
        given += ["(%s := %sd.%s)" % (ident(camel(t)), "some " if t != n and forms[n] == "required" else "", ident(camel(n)))
                  for n, t in plan.law_names(law)]
        out += ["namespace %s" % spaces[1], "",
                doc("Python's `%s.%s` of this distribution: the object with its parameters, shift and scale." % (
                    o["module"], o["name"])),
                "def Frozen.law (d : Frozen) : IO _root_.%s.%s :=" % (spaces[0], object_ident(o["makes"])),
                "  _root_.%s.%s %s (kwargs := d.kwargs)" % (spaces[0], o["fit"]["lean_name"], " ".join(given)), "",
                "end %s" % spaces[1], ""]
    return "\n".join(out)


def sentence_end(text):
    """`text` as one or more whole sentences."""
    line = " ".join(text.split())
    return line if line.endswith(".") else line + "."


def function_parts(functions, eparts=()):
    parts = {}
    slot = 0
    answers = plan.object_answers(functions)  # (lane w779: written with the object it answers, `objects_text`)
    bodies = plan.method_bodies(functions)  # (private to the file of the objects whose methods they are: `objects_text`)
    for k in range(0, len(functions), FUNCTIONS_PER_FILE):
        out = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
               "-- The functions %d .. %d of the offered ones, each in its module's namespace." % (
                   k, min(k + FUNCTIONS_PER_FILE, len(functions)) - 1), REGEN, "import Mojolearn.Runtime"]
        if any((one_state(f) or (None,))[0] for f in functions[k:k + FUNCTIONS_PER_FILE]):
            # audit w632a: a function of this part returns a class (one_state): the estimator parts that declare the
            # classes (they import the runtime only, so no cycle), as Constructors.lean imports them
            out += ["import Mojolearn.Generated.%s" % m for m in eparts]
        out.append("")
        current = None
        for f in functions[k:k + FUNCTIONS_PER_FILE]:
            if f["path"] in bodies:
                slot += 1
                continue
            ns = "Mojolearn" + ("." + f["lean_namespace"] if f["lean_namespace"] else "")
            if ns != current:
                if current:
                    out += ["end %s" % current, ""]
                out += ["namespace %s" % ns, ""]
                current = ns
            if f["path"] not in answers:
                out += function_text(f, slot)
            slot += 1
        if current:
            out += ["end %s" % current, ""]
        parts["Functions.Part%02d" % (k // FUNCTIONS_PER_FILE)] = "\n".join(out)
    return parts


# ---- the constants


def constants_text(plans, namespaces, functions, estimators):
    plans = plan.plans_of(plans)
    words = plans["words"]
    left = []
    by_ns = {}
    taken = {}
    for f in functions:
        taken.setdefault(f["lean_namespace"], set()).add(f["lean_name"])
    top = set(RUNTIME_NAMES) | {e["name"] for e in estimators}
    for c in plans["constants"]:
        module = c["module"] or ""
        label = "%s.%s" % (module, c["name"]) if module else c["name"]
        try:
            ns = namespaces.get(module, "") if module else ""
            if isinstance(ns, Refused):
                raise ns
            # (lane adapter-names: names.plain first: a dot or dash of a constant's name is "_")
            name = def_name(name_rule.plain(LANG, c["name"]), "the constant")
            if not module and name in top:
                raise Refused("the name %s is the runtime's or an estimator's" % name)
            if name in taken.setdefault(ns, set()):
                raise Refused("the name %s is taken in its namespace" % name)
            typ, lit = constant_literal(c["value"])
        except Refused as r:
            left.append((label, None, "Lean: %s" % r))
            continue
        taken[ns].add(name)
        by_ns.setdefault(ns, []).append([doc((c["doc"] or name) + renamed_note(c["name"], name, cameled=False)),
                                         "def %s : %s := %s" % (name, typ, lit), ""])
    out = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
           "-- The schema hash the generated files were written from (checked when the core library loads), the",
           "-- interface version, and the public constants, each in its module's namespace.", REGEN,
           "import Mojolearn.Runtime", "", "namespace Mojolearn", "",
           doc("The hash of the estimator schema these files were generated from: the loaded library must have been "
               "built from the same (checked when it loads)."),
           "def schemaHash : UInt64 := %d" % (int(words["stated"].get("schema_hash", 0)) % 2 ** 64), "",
           doc("The C interface version these files were generated for."),
           "def abiVersion : Nat := %d" % int(words["abi_version"]), "",
           doc("The Mojolearn version these files were generated for."),
           "def packageVersion : String := %s" % lean_string(str(words["package_version"])), "",
           # (no `initialize`: Lean runs initializers in its interpreter at build time, where the C shim is not
           # loaded; the library is checked against the C header at every load, and against these files here)
           doc("Loads the core library now and checks that it was built from the schema these files were generated "
               "from (the library is loaded at the first call otherwise, checked against the C header)."),
           "def load : IO Unit := Runtime.expectSchema schemaHash", ""]
    # (2026-12-14: `stateHandleOutputs`, the table only lean/Tests/Main.lean's replay read, is deleted with it)
    for c in by_ns.get("", []):
        out += c
    out += ["end Mojolearn", ""]
    for ns in sorted(k for k in by_ns if k):
        out += ["namespace Mojolearn.%s" % ns, ""]
        for c in by_ns[ns]:
            out += c
        out += ["end Mojolearn.%s" % ns, ""]
    return "\n".join(out), left


# ---- the verify


def verify_text(plans):
    """`verify` and `verifyCoverage` from the manifest's "verify" tables: one runtime call each, the RESULT's columns
    read by name; the kind and outcome codes as the manifest's words, the coverage flags as Bools. Nothing compared."""

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        return "#[%s]" % ", ".join(lean_string(w) for w, _ in ordered)

    out = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
           "-- THE CORE VERIFY (interface version 12; the manifest's \"verify\" tables).", REGEN,
           "import Mojolearn.Runtime", "", "namespace Mojolearn", ""]
    verify = plan.plans_of(plans)["verify"]   # the plan's verify tables, None without them
    if not verify:
        return "\n".join(out + ["end Mojolearn", ""])
    report = verify["report"] or []
    coverage = verify["coverage"] or []
    out += ["/-- The verify's outcome words, by code. -/",
            "def verifyOutcomeWords : Array String := %s" % words(verify["outcomes"] or {}), "",
            "/-- The verify's kind words, by code. -/",
            "def verifyKindWords : Array String := %s" % words(verify["kinds"] or {}), "",
            "private def verifyWord (words : Array String) (x : Int64) : String := words.getD x.toInt.toNat \"?\"", ""]

    def table(struct, cols, coverage_table):
        lines = ["/-- One row of %s. -/" % ("the coverage listing" if coverage_table else "the verify report"),
                 "structure %s where" % struct]
        for name, kind in cols:
            if kind == "text":
                typ = "String"
            elif name in ("kind", "outcome"):
                typ = "String"
            else:
                typ = "Bool" if coverage_table else "Int64"
            lines.append("  %s : %s" % (ident(camel(name), "field"), typ))
        lines.append("  deriving Repr")
        lines.append("")
        return lines

    def reader(struct, cols, coverage_table):
        lines = []
        for name, kind in cols:
            c = ident(camel(name))
            reader_fn = "Runtime.columnTexts" if kind == "text" else "Runtime.columnInts"
            lines.append("  let %s := %s v %s" % (c, reader_fn, lean_string(name)))
        first = ident(camel(cols[0][0]))
        fields = []
        for name, kind in cols:
            c = ident(camel(name))
            if kind == "text":
                fields.append("%s := %s.getD i \"\"" % (c, c))
            elif name == "outcome":
                fields.append("%s := verifyWord verifyOutcomeWords (%s.getD i 0)" % (c, c))
            elif name == "kind":
                fields.append("%s := verifyWord verifyKindWords (%s.getD i 0)" % (c, c))
            elif coverage_table:
                fields.append("%s := %s.getD i 0 != 0" % (c, c))
            else:
                fields.append("%s := %s.getD i 0" % (c, c))
        lines.append("  return (Array.range %s.size).map fun i => ({ %s } : %s)" % (first, ", ".join(fields), struct))
        return lines

    out += table("VerifyRow", report, False)
    out += table("CoverageRow", coverage, True) if coverage else []
    out += [doc("Verify this library's bits: every estimator and function lane of the core's verify runs on its small "
                "fixture and the core compares its digest with the one reference recorded for the lane (the same on "
                "every device in identical mode). `tamper` changes each lane's first input word by one unit in its "
                "last place first. Only \"matched\" is a pass: an \"owed\" lane has no recorded reference yet. `%s` "
                "names one lane to run (an estimator's class name or a function's path); `none` runs every lane."
                % verify["test"]),
            "def verify (tamper : Bool := false) (%s : Option String := none) : IO (Array VerifyRow) := do"
            % verify["test"],
            "  let which ← match %s with" % verify["test"],
            "    | some name => Runtime.verifyLane name",
            "    | none => pure (%d : Int64)" % verify["all"],
            "  let v ← Runtime.verifyIn 0 (if tamper then %d else 0) which" % int(verify["tamper"])]
    out += reader("VerifyRow", report, False)
    out.append("")
    if coverage:
        out += [doc("Which estimators and functions the verify covers: whether each has a lane, a fixture, a digest "
                    "and a recorded reference, and why it has no lane."),
                "def verifyCoverage : IO (Array CoverageRow) := do",
                "  let v ← Runtime.verifyIn 1 0 (%d : Int64)" % verify["all"]]
        out += reader("CoverageRow", coverage, True)
        out.append("")
    out += ["end Mojolearn", ""]
    return "\n".join(out)


# (Deleted, lane adapters-thin Layer 3: the conformance emitters, WHOLE_SKIPS, case_value, kwargs_literal,
# CASE_STRUCTS, case_field, CASE_FIELD, case_fields, case_record and conformance_text, which wrote
# lean/Tests/ConformanceGenerated.lean. lean/Tests/Main.lean reads THE ONE CASE FILE, src/capi/tests/conformance.d
# (tools/ops/conformance_cases.py), with its own skip table.)


# ---- render


def _binder_cores(m):
    """The core names of a method's binders, in `method_binders`' order."""
    return (list(input_names(m)) + [a["name"] for a in m["arrays"] if not a["held"] and not a["held_by"]]
            + [q["name"] for q in m["params"]])


def identifiers(plans):
    """THE NAME CHECK'S VIEW (lane adapter-names; tools/ops/check_adapter_names.py): (scope, kind, core name, emitted
    text) of every identifier `render` writes from a manifest name, from the same offer and the same naming functions
    (camel, ident, def_name). Scopes are Lean's: "namespace:<N>" (a definition), "structure:<S>" (a field),
    "def:<f>" (a binder)."""
    plans = plan.plans_of(plans)
    estimators, _ = lean_offered(plans)
    classes = [e for e in estimators if not e.get("named_ctor")]
    namespaces = module_namespaces(plans, classes)
    functions, _ = lean_functions(plans, namespaces, classes)
    top = "namespace:Mojolearn"
    by_name = {e["name"]: e for e in classes}
    for e in classes:
        name = e["name"]
        ns = "namespace:Mojolearn.%s" % name
        yield top, "estimator", name, name
        for p in e["params"]:
            yield "structure:Mojolearn.%s.Params" % name, "field", p["name"], ident(camel(p["name"]), "field")
        for m in e["offered_methods"]:
            yield ns, "method", m["name"], m["lean_name"]
            for core, b in zip(_binder_cores(m), method_binders(m)):
                yield "def:Mojolearn.%s.%s" % (name, m["lean_name"]), "param", core, ident(b)
        for a in e["offered_attributes"]:
            yield ns, "attribute", a["name"], a["lean_name"]
    for e in estimators:
        if not e.get("named_ctor"):
            continue
        cls, ctor = e["named_ctor"]
        if cls not in by_name:
            continue
        fn = def_name(camel(ctor), "the constructor")
        struct = fn[:1].upper() + fn[1:] + "Params"
        taken = by_name[cls].setdefault("lean_taken", set())   # (constructors_text's own refusal)
        if fn in taken or struct in taken:
            continue
        taken.update((fn, struct))
        yield "namespace:Mojolearn.%s" % cls, "method", e["name"], fn
        for p in e["params"]:
            yield "structure:Mojolearn.%s.%s" % (cls, struct), "field", p["name"], ident(camel(p["name"]), "field")
    for module, ns in namespaces.items():
        if isinstance(ns, Refused):
            continue
        parts = ns.split(".")
        for k, part in enumerate(parts):
            scope = "namespace:Mojolearn" + "".join("." + x for x in parts[:k])
            yield scope, "module", ".".join(module.split(".")[:k + 1]), part
    for f in functions:
        fns = "Mojolearn" + ("." + f["lean_namespace"] if f["lean_namespace"] else "")
        yield "namespace:" + fns, "function", f["path"] or f["name"], f["lean_name"]
        for _, pname, _, _ in f["lean_signature"]:
            yield "def:%s.%s" % (fns, f["lean_name"]), "param", pname, ident(camel(pname))
    # lane w656 (T9): each frozen distribution's structure, its fields and methods (`frozen_text`)
    for module, (holds, fs) in plan.frozen_modules(functions).items():
        fns = "Mojolearn" + ("." + fs[0]["lean_namespace"] if fs[0]["lean_namespace"] else "")
        yield "namespace:" + fns, "type", module + ".Frozen", "Frozen"
        for pname in [s[1] for s in fs[0]["lean_signature"] if s[1] in holds]:
            yield "structure:%s.Frozen" % fns, "field", pname, ident(camel(pname))
        for f in fs:
            yield "namespace:%s.Frozen" % fns, "method", f["path"], f["lean_name"]
    # lane w779: each object that holds a fit, its fields and methods (`objects_text`)
    object_names_set(functions)
    for o in plan.objects(functions):
        if o["same_name"]:
            continue
        space = o["kind"]["methods"][0]["function"]["lean_namespace"]
        fns = "Mojolearn" + ("." + space if space else "")
        yield "namespace:" + fns, "type", "%s.%s" % (o["module"], o["name"]), object_ident(o["name"])
        if o["makes"] == o["name"]:
            for name in dict.fromkeys(list(o["holds"]) + [k for k, _ in o["keeps"]]):
                yield "structure:%s.%s" % (fns, object_ident(o["name"])), "field", name, ident(camel(name))
            for m in o["kind"]["methods"]:
                yield "namespace:%s.%s" % (fns, object_ident(o["name"])), "method", m["name"], (
                    "call" if m["name"] == "__call__" else ident(camel(m["name"])))
    # the constants (constants_text's offer: a refused one is not written)
    taken = {}
    for f in functions:
        taken.setdefault(f["lean_namespace"], set()).add(f["lean_name"])
    tops = set(RUNTIME_NAMES) | {e["name"] for e in classes}
    for c in plans["constants"]:
        module = c["module"] or ""
        try:
            ns = namespaces.get(module, "") if module else ""
            if isinstance(ns, Refused):
                continue
            name = def_name(name_rule.plain(LANG, c["name"]), "the constant")
            if (not module and name in tops) or name in taken.setdefault(ns, set()):
                continue
            constant_literal(c["value"])
        except Refused:
            continue
        taken[ns].add(name)
        yield "namespace:Mojolearn" + ("." + ns if ns else ""), "constant", c["name"], name
    verify = plans["verify"]
    if verify:
        for struct, cols in (("VerifyRow", verify["report"] or []), ("CoverageRow", verify["coverage"] or [])):
            for core, _ in cols:
                yield "structure:Mojolearn.%s" % struct, "field", core, ident(camel(core), "field")
    # (lane adapters-thin Layer 3: the test structures are lean/Tests/Main.lean's own, no generated case fields)


def _lean_value(kind, value):
    """The Lean `Arg` of a case's value (a state handle argument: the model `state`)."""
    if kind == "estimator":
        return "Arg.given (.estimator state.model)"
    if kind == "int":
        return "Arg.given (.int %d)" % int(value)
    if kind == "float":
        return "Arg.given (.float %r)" % float(value)
    if kind == "bool":
        return "Arg.given (.bool %s)" % ("true" if value else "false")
    return "Arg.given (.text %s)" % lean_string(value)


def forms_typed_lean(plans, estimators, functions):
    """THE TYPED ENTRIES OF THE FORMS TEST (lean/StubFormsTyped.lean): one generated function and one generated
    constructor per distinct signature shape (plan.forms_cases, filtered by this language's offer), each called with
    plain values over the stub library and its record (stub.last) checked; every argument by name."""
    by_path = {f["path"]: f for f in functions}
    plain = {e["name"] for e in estimators if not e.get("named_ctor")}

    def callable_here(c):
        # a case the Lean wrapper can be called with: every array argument Lean requires (a list, a named block, a
        # required array: no default) is one the case gives (the third run: cross_vendor.ordered_fold's required
        # `gradients` list, which the plan's case leaves out, did not compile); else the shape's next function is taken
        f = by_path.get(c["path"])
        if f is None:
            return False
        given = {n for n, _form, _r in c["arrays"]}
        # (a list argument the case does not send is given as the empty list #[], which sends no array: the call the
        # expected calls describe, e.g. cross_vendor.ordered_fold without `gradients`)
        # (an OPTIONAL named block has the default #[] since 2026-12-21, cross_vendor.state_hash's `state`: not required)
        return all(pname in given for what, pname, kind, spec in f["lean_signature"]
                   if what == "array" and kind in ("named", "required")
                   and not (kind == "named" and isinstance(spec, dict) and spec.get("optional")))

    cases = plan.forms_cases(callable_here, plain, LANG)
    out = ["/-", "SPDX-License-Identifier: Apache-2.0", "",
           "GENERATED by tools/ops/gen_adapters.py --lang lean from capi/mojolearn_api.json; do not edit.", "",
           "THE TYPED ENTRIES OF THE FORMS TEST (tools/ops/adapter_forms.sh): ONE generated function and ONE generated",
           "constructor per distinct signature shape of the schema (tools/ops/adapter_templates/plan.py forms_cases), each",
           "called with plain values over the stub library, which answers these functions by their real paths and computes",
           "nothing; its record of the call (stub.last) shows the name, the arrays in order with their ranks, shapes and",
           "sums, and each value's kind and value. Run as StubForms.lean is:",
           "", "    lake env lean --load-dynlib=<the built library> --run StubFormsTyped.lean", "-/",
           "import Mojolearn", "open Mojolearn", "",
           "def lastRecord : IO String := do",
           "  match (← Runtime.function 0xFFFFFFFF \"stub.last\" #[] #[]) with",
           "  | .text s => return s",
           "  | .fields fs => return (match fs.find? (·.1 == \"call\") with | some (_, .text s) => s | _ => \"\")",
           "  | _ => return \"\"", "",
           "-- (expected_calls.json array_data: array k is sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k)",
           "def typedArray (rank : Nat) (offset : Float) : NDArray :=",
           "  if rank == 2 then NDArray.ofFloatArray ⟨#[1 + offset, 2 + offset, 3 + offset, 4 + offset]⟩ #[2, 2]",
           "  else NDArray.ofFloatArray ⟨#[1 + offset, 2 + offset, 3 + offset]⟩ #[3]",
           "",
           "-- " + forms_expect.BY_HEAD,
           "def checkRecord (record : String) (expect : List (String × List String)) : Bool := Id.run do",
           "  let lines := record.splitOn \"\\n\"",
           "  for (head, parts) in expect do",
           "    match lines.findIdx? (fun l => l == head || l.startsWith (head ++ \" \")) with",
           "    | none => return false",
           "    | some idx =>",
           "      if !parts.all (fun p => (lines[idx]!.splitOn p).length > 1) then return false",
           "  return true", "",
           "def main : IO UInt32 := do",
           "  let failures ← IO.mkRef (0 : Nat)",
           "  let case (name : String) (act : IO Bool) : IO Unit := do",
           "    try",
           "      if ← act then IO.println s!\"PASS {name}\" else do",
           "        failures.modify (· + 1)",
           "        IO.println s!\"FAIL {name}: {← lastRecord}\"",
           "    catch e =>",
           "      failures.modify (· + 1)",
           "      IO.println s!\"FAIL {name}: {e}\"",
           "  let state ← %s.new {}" % plan.FORMS_STATE_CLASS]

    def expect_lean(expect):
        return forms_expect.expected(expect, lean_string, "[%s]", "(%s, [%s])")

    for c in cases["functions"]:
        f = by_path[c["path"]]
        ns = f["lean_namespace"]
        where = ".".join(["Mojolearn"] + ([ns] if ns else []) + [f["lean_name"]])
        kinds = {pname: kind for what, pname, kind, _s in f["lean_signature"] if what == "array"}
        args = []
        for n, _form, rank in c["arrays"]:
            arr = "typedArray %d %d" % (rank, c["offsets"][n])
            args.append("(%s := %s)" % (ident(camel(n)), "(Option.some (%s))" % arr if kinds.get(n) == "optional"
                                        else "(%s)" % arr))
        given = {n for n, _form, _r in c["arrays"]}
        for what, pname, kind, _s in f["lean_signature"]:
            if what == "array" and kind == "list" and pname not in given:
                args.append("(%s := #[])" % ident(camel(pname)))
        for n, kind, v, _req in c["values"]:
            args.append("(%s := %s)" % (ident(camel(n)), _lean_value(kind, v)))
        out += ["  case %s do" % lean_string(c["path"]),
                "    let _ ← %s %s" % (where, " ".join(args)),
                "    return checkRecord (← lastRecord) %s" % expect_lean(c["expect"])]
        if not c["session"] or "Session" not in plain:
            continue
        # lane w885: the same function called in a session, a tensor for each array
        args = ["(%s := %s)" % (ident(camel(n)), "(Option.some x.asArray)" if kinds.get(n) == "optional" else "x.asArray")
                for n, _form, _rank in c["arrays"]]
        args += ["(%s := #[])" % ident(camel(pname)) for what, pname, kind, _s in f["lean_signature"]
                 if what == "array" and kind == "list" and pname not in given]
        args += ["(%s := %s)" % (ident(camel(n)), _lean_value(kind, v)) for n, kind, v, _req in c["values"]]
        out += ["  case %s do" % lean_string(c["path"] + " in a session"),
                "    let s ← Session.new {}", "    let x ← s.tensor (typedArray 1 0)", "    let _ := x",
                "    let _ ← %s %s (kwargs := s.here)" % (where, " ".join(args)),
                "    return checkRecord (← lastRecord) %s" % expect_lean(c["session"])]
    out += session_script_lean(cases["session_calls"], by_path, plain, expect_lean)
    for c in cases["estimators"]:
        fields = ", ".join("%s := %s" % (ident(camel(n)), _lean_value(kind, v)) for n, kind, v, _req in c["values"])
        out += ["  case %s do" % lean_string(c["name"]),
                "    let _ ← %s.new { %s }" % (c["name"], fields) if fields else
                "    let _ ← %s.new {}" % c["name"],
                "    return checkRecord (← lastRecord) %s" % expect_lean(c["expect"])]
    for e in estimators:
        lines = varargs_lean(e, e["name"]) if not e.get("constructs") else []
        if not lines:
            continue
        # lane w664 (the manifest's class-level "varargs", `varargs_lean`): the array of models makes the SAME C call
        # as the field given the list (one estimator list of the same two handles): the two records are equal
        fn = lines[1].split()[1]
        field = ident(camel(e["varargs_param"]["name"]))
        out += ["  case %s do" % lean_string(e["name"] + " varargs"),
                "    let a ← %s.new {}" % plan.FORMS_STATE_CLASS,
                "    let b ← %s.new {}" % plan.FORMS_STATE_CLASS,
                "    let _ ← %s.new { %s := .given (.estimators #[] #[.model a, .model b]) }" % (e["name"], field),
                "    let listed ← lastRecord",
                "    let _ ← %s.%s #[a, b]" % (e["name"], fn),
                "    let varied ← lastRecord",
                "    return (listed.splitOn \"kind=ESTIMATOR_LIST\").length > 1 && varied == listed"]
    out += ["  let _ := state", "  let failed ← failures.get",
            "  IO.println s!\"lean stub forms (typed entries): {failed} failure(s)\"",
            "  return if failed == 0 then 0 else 1", ""]
    return "\n".join(out)


def session_script_lean(script, by_path, plain, expect_lean):
    """lane w897: the session's script (expected_calls.json "session_calls") as this language writes it."""
    if script is None or "Session" not in plain or script["class"] not in plain:
        return []
    ids = script["ids"]
    fields = ", ".join("%s := %s" % (ident(camel(v["name"])), _lean_value(v["kind"], v["value"])) for v in script["values"])
    opened = ["    let s ← Session.new {}", "    let x ← s.tensor (typedArray 1 0)",
              "    let est ← %s.newIn s { %s }" % (script["class"], fields)]

    def checked(expect):
        return "checkRecord (← lastRecord) %s" % expect_lean(expect)

    def asked(name, before, call, want, expect):
        return ["  case %s do" % lean_string(name)] + opened + before + [
            "    let got ← %s" % call, "    let id := match got with | .tensor _ id => id | _ => 0",
            "    return id == %d && %s" % (want, checked(expect))]

    fit = ["    let _ ← est.fit #[x]"]
    out = ["  case \"an estimator made in a session\" do"] + opened + [
        "    let record ← lastRecord", "    let _ := est",
        "    let sent := [%s].filter fun name => (record.splitOn (\"t\" ++ name ++ \",\")).length > 1" % ", ".join(
            lean_string(n) for n in script["absent"]),
        "    return sent.isEmpty && checkRecord record %s" % expect_lean(script["made"]),
        "  case \"PLANTED: a lost keyword is caught\" do", "    let s ← Session.new {}",
        "    let _ ← %s.newIn s" % script["class"],
        "    return !(checkRecord (← lastRecord) %s)" % expect_lean(script["made"]),
        "  case \"fit in a session\" do"] + opened + fit + [
        "    let record ← lastRecord", "    let id := match ← est.tensor with | .tensor _ id => id | _ => 0",
        "    return id == %d && checkRecord record %s" % (ids["fitted"], expect_lean(script["fit"]))]
    out += asked("transform in a session", fit, "est.transform #[x]", ids["transform"], script["transform"])
    out += asked("fit_transform in a session", fit, "est.fitTransform #[x]", ids["fit_transform"], script["fit_transform"])
    out += asked("an attribute in a session", fit + ["    let _ ← est.fitTransform #[x]"],
                 "est.attribute %s" % lean_string(script["attribute"]), ids["attribute"], script["read"])
    out += ["  case \"a member the class has not, in a session\" do"] + opened + [
        "    try", "      let _ ← est.%s #[x]" % ident(camel(script["refused"]["member"])), "      return false",
        "    catch e => return (e.toString.splitOn %s).length > 1" % lean_string(script["refused"]["words"])]

    def called(path, arrays):
        f = by_path[path]
        where = ".".join(["Mojolearn"] + ([f["lean_namespace"]] if f["lean_namespace"] else []) + [f["lean_name"]])
        return "%s %s (kwargs := s.here)" % (where, " ".join("(%s := %s)" % (ident(camel(n)), v) for n, v in arrays))

    one, several = script["array"], script["several"]
    if one is not None and one["path"] in by_path:
        out += ["  case \"an array of the caller's in a session\" do", "    let s ← Session.new {}",
                "    let _ ← " + called(one["path"], [(one["name"], "(typedArray 1 %d)" % int(one["data"][0] - 1))]),
                "    return " + checked(one["expect"])]
    if several is not None and several["path"] in by_path:
        arrays = [pname for what, pname, _k, _s in by_path[several["path"]]["lean_signature"] if what == "array"]
        wanted = ", ".join("(%s, %d)" % (lean_string(n), ids[n]) for n in several["leading"] + several["more"])
        out += ["  case \"several outputs in a session\" do", "    let s ← Session.new {}",
                "    let x ← s.tensor (typedArray 1 0)",
                "    let got ← " + called(several["path"], [(n, "x.asArray") for n in arrays]),
                "    let expected : List (String × Int64) := [%s]" % wanted,
                "    return expected.all fun (name, want) => match got.field? name with | some (.tensor _ id) => id == want "
                "| _ => false"]
    return out


LEAN_DTYPE = {"F32": (".f32", "<f"), "F64": (".f64", "<d"), "I32": (".i32", "<i"), "I64": (".i64", "<q")}

CROSS_LANGUAGE_LEAN = r'''import Mojolearn
open Mojolearn

def oneLine (s : String) : String := s.map (fun c => if c == '\n' || c == '\t' || c == '\r' then ' ' else c)

def line (name part text : String) : IO Unit := IO.println s!"XLANG\t{name}\t{part}\t{text}"

def refusedLine (name part text : String) : IO Unit := line name part s!"REFUSED\t{oneLine text}"

/-- the JSON text of a function's answer (one TEXT value, or texts: the same text) -/
def textOf : Value → Except String String
  | .text s => .ok s
  | .texts a => .ok (String.join a.toList)
  | v => .error s!"the answer is not its JSON text: {v}"

/-- THE ANSWER'S FORM (every language's rule, adapter_templates/cross_language.py): rank 2, rows x cols (a vector
n x 1, a number 1 x 1); only the shape is set, the buffer and dtype are the core's answer's -/
def form2 (a : NDArray) : Except String NDArray :=
  match a.shape.size with
  | 0 => .ok { a with shape := #[1, 1] }
  | 1 => .ok { a with shape := #[a.shape[0]!, 1] }
  | 2 => .ok a
  | n => .error s!"the answer is of rank {n} (the test digests rank 2 at most)"

/-- THE DIGEST of one answer: the core's function digest, ONE call. An answer the adapter did not hand back as an
array of its stored dtype (a Lean number list) is refused in words, never retyped here. -/
def digestOf (name part : String) (v : Value) : IO Unit := do
  match v with
  | .array a =>
    match form2 a with
    | .ok b =>
      -- the line names the dtype and rows x cols of the array handed over (the verdict compares them)
      match textOf (← Mojolearn.digest (.array b)) with
      | .ok t => line name part s!"{t}\t{b.dtype.name}\t{b.shape[0]!}x{b.shape[1]!}"
      | .error t => refusedLine name part t
    | .error t => refusedLine name part t
  | other => refusedLine name part s!"the answer is {other}, not an array of its stored dtype"

/-- (lane w669) A list of str (a text column's answer, `Value.texts`): handed to digest as that list, its TEXT array
(`NDArray.ofStrings`: the core's text digest, the same in every language); the line's dtype word TEXT and rows x cols
its count x 1. -/
def digestTexts (name part : String) (v : Value) : IO Unit := do
  match v with
  | .texts xs =>
    match NDArray.ofStrings xs with
    | .ok a =>
      match textOf (← Mojolearn.digest (.array a)) with
      | .ok t => line name part s!"{t}\tTEXT\t{xs.size}x1"
      | .error t => refusedLine name part t
    | .error t => refusedLine name part t
  | other => refusedLine name part s!"the answer is {other}, not a list of str"

def estimatorCase (ran : IO.Ref Nat) (name cls : String) (values : Kwargs) (fit : Bool) (X : NDArray)
    (y : Option NDArray) (method : Option String) : IO Unit := do
  ran.modify (· + 1)
  let part := if fit then "state" else method.getD "state"
  try
    let m ← Runtime.construct cls values Option.none
    if fit then
      let _ ← Runtime.call m Runtime.noSlot "fit" (Option.some X) y Option.none #[]
      line name "state" (← Runtime.digest m 0)
    match method with
    | Option.some meth =>
      try
        digestOf name meth (← Runtime.call m Runtime.noSlot meth (Option.some X) Option.none Option.none #[])
      catch e => refusedLine name meth (toString e)
    | Option.none => pure ()
  catch e => refusedLine name part (toString e)

/-- lane w646b (the attribute kind): made and fitted as an estimator case, then the attribute read by name
(Runtime.attr, the core's one attribute answer: a dense attribute its array, a composed one a `Value.fields` by Python
name), each listed (field, part) digested -/
def attributeCase (ran : IO.Ref Nat) (name cls : String) (values : Kwargs) (X : NDArray) (y : Option NDArray)
    (attr : String) (fields : Array (String × String)) : IO Unit := do
  ran.modify (· + 1)
  try
    let m ← Runtime.construct cls values Option.none
    let _ ← Runtime.call m Runtime.noSlot "fit" (Option.some X) y Option.none #[]
    line name "state" (← Runtime.digest m 0)
    let first := (fields[0]?.map (·.2)).getD attr
    try
      let v ← Runtime.attr m attr
      for (field, part) in fields do
        if field == attr then
          digestOf name part v
        else
          match v with
          | .fields fs =>
            match fs.find? (·.1 == field) with
            | Option.some (_, x) => digestOf name part x
            | Option.none => refusedLine name part s!"the attribute's answer has no field {field}"
          | other => refusedLine name part s!"the attribute is {other}, not fields by name"
    catch e => refusedLine name first (toString e)
  catch e => refusedLine name "state" (toString e)

def functionCase (ran : IO.Ref Nat) (name path output : String) (arrays : Array (String × Option NDArray))
    (values : Kwargs) : IO Unit := do
  ran.modify (· + 1)
  try
    let v ← Runtime.function Runtime.noSlot path arrays values
    -- one output answers itself; several a `Value.fields` (the one named is digested)
    let out := match v with
      | .fields fs => (match fs.find? (·.1 == output) with | Option.some (_, x) => x | Option.none => v)
      | x => x
    digestOf name output out
  catch e => refusedLine name output (toString e)

-- lane w691 (the CPU DLPack element, cross_language.py `_dlpack_case`): each array LENT as a kDLCPU tensor by the core
-- (DLPackTensor.lend), given as itself (NDArray.ofDLPack, the direct form) to the same call; each tensor freed once
-- after it (DLPackTensor.free). A lend the core refuses is the case's REFUSED line.
def dlpackFunctionCase (ran : IO.Ref Nat) (name path output : String) (arrays : Array (String × NDArray))
    (values : Kwargs) : IO Unit := do
  -- (lane w691a: `try` / `catch` with a `let mut` set in the catch, the forms test's form (StubForms.lean "a count read
  -- exactly"); was `try ... finally` inside `do`, used nowhere else here. functionCase catches its own refusals, so only
  -- a lend is caught; a tensor lent before a refused lend is freed by its finalizer)
  let mut lent : Array (String × DLPackTensor) := #[]
  let mut refusal : Option String := Option.none
  try
    for (k, a) in arrays do
      lent := lent.push (k, ← DLPackTensor.lend a)
  catch e =>
    refusal := Option.some (toString e)
  match refusal with
  | Option.some why =>
    ran.modify (· + 1)
    refusedLine name output why
  | Option.none =>
    functionCase ran name path output (lent.map fun (k, t) => (k, Option.some (NDArray.ofDLPack t))) values
    for (_, t) in lent do DLPackTensor.free t

def main : IO UInt32 := do
  IO.println s!"INSTALL_CHECK library {← Mojolearn.Runtime.load}"
  match textOf (← runtimeReport) with
  | .ok t => IO.println s!"INSTALL_CHECK report {t}"
  | .error t =>
    IO.println s!"INSTALL_CHECK error: {t}"
    return 1
  let ran ← IO.mkRef (0 : Nat)
'''


def _lean_bytes(dtype, shape, data):
    """A case array as the exact bytes of its dtype (little-endian, row-major): NDArray.ofBytes, as every language's
    arrays are the same element bytes."""
    import struct
    word, fmt = LEAN_DTYPE[dtype]
    raw = struct.pack("%s%d%s" % (fmt[0], len(data), fmt[1]), *data)
    return "(NDArray.ofBytes (ByteArray.mk #[%s]) %s #[%s])" % (", ".join(str(b) for b in raw), word,
                                                               ", ".join(str(s) for s in shape))


def _lean_kwarg(kind, value):
    if kind == "int":
        return ".int (%d)" % int(value)
    if kind == "float":
        return ".float (%r)" % float(value)
    if kind == "bool":
        return ".bool %s" % ("true" if value else "false")
    return ".text %s" % lean_string(value)


def cross_language_lean(plans):
    """THE LEAN CASE RUNNER of the one-time cross-language identity test (lean/cross_language/Main.lean;
    adapter_templates/cross_language.py: the cases and the lines printed). Run only by that test, as the install check's
    program of tools/ops/install_checks.sh's lean unit (INSTALL_PROGRAM=cross_language): a fresh Lake project requiring
    the package by tag. The runtime's own one-call forms (Runtime.construct, Runtime.call, Runtime.function by path: what
    every generated wrapper calls with its slot); every digest is the core's (Runtime.digest, Mojolearn.digest)."""
    cases = cross_language.cases(plans)
    out = ["/-", "SPDX-License-Identifier: Apache-2.0", "",
           "GENERATED by tools/ops/gen_adapters.py --lang lean from capi/mojolearn_api.json; do not edit.", ""]
    out += list(cross_language.NOTICE)
    out += ["", "The Lean case runner of the cross-language identity test (docs/verification/CROSS_LANGUAGE_ONCE.md): every",
            "case of tools/ops/cross_language_cases.txt through the installed package; one line per digest. Serial by",
            "nature: one case after another over one library load.", "-/"]
    # (lane w651) the state cases' functions go before main; main calls them after the other cases
    defs, calls = _xl_states_lean(plans)
    head, sep, tail = CROSS_LANGUAGE_LEAN.partition("def main : IO UInt32 := do")
    out += (head + "\n".join(defs) + ("\n\n" if defs else "") + sep + tail).split("\n")
    for c in cases:
        out.append("  -- %s" % c["case"])
        kwargs = "#[%s]" % ", ".join("(%s, %s)" % (lean_string(n), _lean_kwarg(kind, v)) for n, kind, v in c["values"])
        if c["kind"] in ("estimator", "attribute"):
            # (lane w620c) a rank-3 X: an NDArray of shape #[rows, steps, features] (the runtime passes it as one
            # rank-3 strided descriptor)
            x = _lean_bytes(*c["x_array"])
            y = "(Option.some %s)" % _lean_bytes(*c["y_array"]) if c["y_array"] else "Option.none"
            if c["kind"] == "attribute":
                # lane w646b (the attribute kind): `attributeCase` above, (field, part) per listed field
                fields = "#[%s]" % ", ".join("(%s, %s)" % (lean_string(f), lean_string(part))
                                             for f, part, _dtype in c["attribute_rows"])
                out.append("  attributeCase ran %s %s %s %s %s %s %s" % (
                    lean_string(c["case"]), lean_string(c["estimator"]), kwargs, x, y, lean_string(c["attribute"]), fields))
                continue
            out.append("  estimatorCase ran %s %s %s %s %s %s %s" % (
                lean_string(c["case"]), lean_string(c["estimator"]), kwargs, "true" if c["fit"] else "false",
                x, y,
                "(Option.some %s)" % lean_string(c["method"]) if c["method"] else "Option.none"))
        elif c.get("dlpack"):
            # lane w691 (the CPU DLPack element): `dlpackFunctionCase` above, the same arrays lent as tensors
            arrays = "#[%s]" % ", ".join("(%s, %s)" % (lean_string(k), _lean_bytes(d, s, data))
                                         for k, d, s, data, _p in c["arrays"])
            out.append("  dlpackFunctionCase ran %s %s %s %s %s" % (lean_string(c["case"]), lean_string(c["path"]),
                                                             lean_string(c["output_name"]), arrays, kwargs))
        else:
            arrays = "#[%s]" % ", ".join("(%s, Option.some %s)" % (lean_string(k), _lean_bytes(d, s, data))
                                         for k, d, s, data, _p in c["arrays"])
            out.append("  functionCase ran %s %s %s %s %s" % (lean_string(c["case"]), lean_string(c["path"]),
                                                       lean_string(c["output_name"]), arrays, kwargs))
    out += calls
    out += ["  IO.println s!\"XLANG_END\\t{← ran.get}\"", "  return 0", ""]
    return "\n".join(out)


def _xl_states_lean(plans):
    """(lane w651) The state cases of the cross-language test (cross_language.state_cases) in the Lean runner, as a Lean
    user writes them: `let d ← SingleCellData.new`, `SingleCellData.set d X (slot := ..) (key := ..)`, the generated
    writeH5ad / `let back ← Adapters.H5ad.readH5ad (path := p)` (the container it returns), `SingleCellData.get back
    ..` and its data field; `let p ← importModel (source := ..)`, `ImportedProgram.run p #[(input, x)]` and the first
    item of its per-output list. The names are the ones this template offers (lean_offered, lean_functions); the h5ad
    file goes in a directory the runner makes (IO.FS.createDirAll) and removes. (defs before main, calls in main)."""
    import struct
    states = cross_language.state_cases(plans)
    if not states:
        return [], []
    estimators, _left = lean_offered(plans)
    classes = [e for e in estimators if not e.get("named_ctor")]
    functions, _fleft = lean_functions(plans, module_namespaces(plans, classes), classes)
    by_path = {f["path"]: f for f in functions}
    offered = {e["name"]: {m["name"]: m["lean_name"] for m in e.get("offered_methods") or []} for e in classes}

    def fn(path):
        f = by_path[path]
        return "Mojolearn." + ("%s." % f["lean_namespace"] if f["lean_namespace"] else "") + f["lean_name"]

    def text(s):
        return "(Arg.given (.text %s))" % lean_string(s)

    # (audit w651a: the answers read with the runtime's own readers, Mojolearn.Value.field? (a field of several
    # outputs' `.fields`) and Value.items? (a list's or tuple's items); deleted: the runner's fieldOf / firstItem, a
    # second copy of them)
    defs, calls = ["/-- (lane w651) the state cases (cross_language.state_cases): a state a function returns, then a "
                   "method on it -/"], []
    for k, c in enumerate(states):
        if c["form"] == "h5ad":
            m = offered.get("SingleCellData") or {}
            if "set" not in m or "get" not in m or any(p not in by_path for p in (
                    "adapters.h5ad.write_h5ad", "adapters.h5ad.read_h5ad", "adapters.single_cell.run")):
                cross_language.GAPS.append((c["case"], "the Lean adapter offers no SingleCellData set / get, "
                                                       "writeH5ad, readH5ad or adapters.single_cell.run"))
                continue
            parts = c["elements"]
            name = lean_string(c["case"])
            defs += ["def stateCase%d (ran : IO.Ref Nat) : IO Unit := do" % k, "  ran.modify (· + 1)",
                     "  let dir : System.FilePath := s!\"xlang_state_{← IO.monoNanosNow}\"",
                     "  let parts : Array String := #[%s]" % ", ".join(lean_string(p[6]) for p in parts),
                     "  try", "    IO.FS.createDirAll dir", "    let d ← Mojolearn.SingleCellData.new"]
            for slot, key, dtype, rows, cols, data, _part in parts:
                # (lane w669) the text element is Lean's own Array String, packed once (NDArray.ofStrings: the TEXT
                # array)
                given = ("(← IO.ofExcept (NDArray.ofStrings #[%s]))" % ", ".join(lean_string(v) for v in data)
                         if dtype == cross_language.TEXT_DTYPE else _lean_bytes(dtype, (rows, cols), data))
                defs.append("    let _ ← Mojolearn.SingleCellData.%s d %s (slot := %s) (key := %s)" % (
                    m["set"], given, text(slot), text(key)))
            # (lane w657a) one workflow step run by the core on the container (its outputs written into it)
            defs += ["    let _ ← %s (function := Arg.given (.text %s)) (arguments := Arg.given (.text %s)) "
                     "(container := Arg.given (.estimator d.model))" % (
                         fn("adapters.single_cell.run"), lean_string(c["step"]["function"]),
                         lean_string(c["step"]["arguments"]))]
            defs += ["    let path := (dir / %s).toString" % lean_string(c["file"]),
                     "    let _ ← %s (filepath := Arg.given (.text path)) (adata := Arg.given (.estimator d.model))"
                     % fn("adapters.h5ad.write_h5ad"),
                     "    let back ← %s (path := Arg.given (.text path))" % fn("adapters.h5ad.read_h5ad"),
                     "    IO.FS.removeDirAll dir"]
            for slot, key, dtype, _rows, _cols, _data, part in parts:
                # (lane w669) the text element's answer (Value.texts) digested as that list (digestTexts)
                defs += ["    try",
                         # (get's several outputs are one Value.fields: its data field by name)
                         "      let got ← Mojolearn.SingleCellData.%s back (slot := %s) (key := %s)" % (
                             m["get"], text(slot), text(key)),
                         "      %s %s %s ((Value.field? got %s).getD Value.none)" % (
                             "digestTexts" if dtype == cross_language.TEXT_DTYPE else "digestOf",
                             name, lean_string(part), lean_string(c["get_output"])),
                         "    catch e => refusedLine %s %s (toString e)" % (name, lean_string(part))]
            defs += ["  catch e =>", "    try IO.FS.removeDirAll dir catch _ => pure ()",
                     "    for part in parts do", "      refusedLine %s part (toString e)" % name, ""]
        else:
            m = offered.get("ImportedProgram") or {}
            if "run" not in m or "import_model" not in by_path:
                cross_language.GAPS.append((c["case"], "the Lean adapter offers no importModel or ImportedProgram run"))
                continue
            b = list(struct.pack("<f", float(c["fill"])))
            name, part = lean_string(c["case"]), lean_string(c["output"])
            defs += ["def stateCase%d (ran : IO.Ref Nat) : IO Unit := do" % k, "  ran.modify (· + 1)", "  try",
                     "    let p ← %s (source := %s)" % (fn("import_model"), text(c["source"]))]
            # (lane w705b) every input of the model, by its name
            for j, (_key, dtype, shape, data) in enumerate(c["inputs"]):
                if data is not None:
                    defs.append("    let x%d := %s" % (j, _lean_bytes(dtype, shape, data)))
                    continue
                # (every element `fill`: the input's float32 bytes, the same in every layout)
                defs += ["    let mut b%d := ByteArray.empty" % j,
                         "    for _ in [0:%d] do" % cross_language.input_count(shape),
                         "      b%d := (((b%d.push %d).push %d).push %d).push %d" % ((j, j) + tuple(b)),
                         "    let x%d := NDArray.ofBytes b%d %s #[%s]" % (j, j, LEAN_DTYPE["F32"][0],
                                                                         ", ".join(str(s) for s in shape))]
            defs += [# (run's one output, the per-output list, is answered as itself (Runtime.callRich: one output
                     # itself): its item is the digested output)
                     "    let answer ← Mojolearn.ImportedProgram.%s p #[%s]" % (m["run"], ", ".join(
                         "(%s, x%d)" % (lean_string(i[0]), j) for j, i in enumerate(c["inputs"]))),
                     "    digestOf %s %s (((Value.items? answer).bind (fun xs => xs[%d]?)).getD answer)" % (
                         name, part, c["index"]),
                     "  catch e => refusedLine %s %s (toString e)" % (name, part), ""]
        calls.append("  stateCase%d ran" % k)
    return defs, calls


def render(manifest, conformance, function_conformance=None):
    """The Lean package's generated files (repo-relative path -> text). `function_conformance` is not read: the Lean
    tests call the functions they check by their generated names."""
    plan.manifest_facts_check(manifest)  # a manifest without the core's facts is refused in words (plan.MANIFEST_FACTS)
    plans = plan.language_plans(LANG, manifest, conformance, function_conformance)   # the manifest is read once
    estimators, left = lean_offered(plans)
    classes = [e for e in estimators if not e.get("named_ctor")]
    namespaces = module_namespaces(plans, classes)
    functions, fleft = lean_functions(plans, namespaces, classes)
    constants, cleft = constants_text(plans, namespaces, functions, classes)
    eparts = estimator_parts(estimators)
    CLASSES.clear()
    CLASSES.update(e["name"] for e in classes)  # (audit w632a: the classes the estimator parts write)
    fparts = function_parts(functions, list(eparts))
    frozen = frozen_text(functions, list(fparts))
    if frozen:
        fparts["Frozen"] = frozen  # lane w656 (T9): after every function part, which it imports
    objects = objects_text(functions, [p for p in fparts if p != "Frozen"])
    if objects:
        fparts["Objects"] = objects  # lane w779: the objects that hold a fit
    ctors, ctleft = constructors_text(estimators, list(eparts))
    files = {}
    base = PKG + "/Mojolearn/Generated"
    for mod, text in list(eparts.items()) + list(fparts.items()):
        files["%s/%s.lean" % (base, mod.replace(".", "/"))] = text
    files[base + "/Constructors.lean"] = ctors
    files[base + "/Constants.lean"] = constants
    files[base + "/Verify.lean"] = verify_text(plans)
    agg = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
           "-- Every generated part of the Lean adapter (lean/Mojolearn.lean imports this module).", REGEN, "--"]
    agg += plan.header_lines(left + ctleft + fleft + cleft, "--")
    agg += ["import Mojolearn.Generated.Constants"]
    agg += ["import Mojolearn.Generated.%s" % m for m in list(eparts) + list(fparts)]
    agg += ["import Mojolearn.Generated.Constructors", "import Mojolearn.Generated.Verify", ""]
    files[PKG + "/Mojolearn/Generated.lean"] = "\n".join(agg)
    # (lane adapters-thin Layer 3: no Tests/ConformanceGenerated.lean: lean/Tests/Main.lean reads
    # src/capi/tests/conformance.d)
    files[PKG + "/StubFormsTyped.lean"] = forms_typed_lean(plans, estimators, functions)
    files[cross_language.RUNNERS["lean"]] = cross_language_lean(plans)  # the one-time cross-language identity test's
    # the C file's vendor, device, mode and warning words, its state-keeping operations and the core functions it calls
    # (ML_ENTRIES: read from the C file itself, r_glue.adapter_entries); lean/c/mojolearn_lean.c includes it
    data = r_glue.core_header_model()
    files[PKG + "/c/mojolearn_lean_words.h"] = plan.c_words_header(
        plans["words"]["stated"], "/* " + HEAD.lstrip("- ") + " */", "MOJOLEARN_LEAN_WORDS_H",
        entries=r_glue.adapter_entries(data, (r_glue.REPO / C_FILE).read_text(encoding="utf-8")))
    # the core's C header INSIDE the package (module note, THE PACKAGE STANDS ALONE)
    files[CORE_HEADER] = core_header(manifest)
    return files


# ---- the catalog's view of an operation (adapter_templates/views.py) -----------------------------------------------

#: what holds for every Lean operation (views.WORDS): data for the catalog and the language's page
VIEW = {
    "import": "import Mojolearn\nopen Mojolearn",
    "arrays": {
        "dense": "an NDArray: NDArray.ofFloatArray values shape, NDArray.ofRows rows (which may fail), NDArray.vector values",
        "sparse": "an NDArray of NDArray.csr", "table": "a Table", "text": "an NDArray of NDArray.ofStrings",
        "absent": "Option.none, or left out"},
    "settings": "a model's as a field of its Params, the name in lowerCamelCase: KMeans.new { nClusters := 3 }; a call's as a "
                "named argument: (forceFinite := true); one left out (.unset) takes the default",
    "answers": "a Value: .array for one array, .fields for several outputs by name",
    "errors": "an IO error whose text is the library's, beginning with its class (ValueError, TypeError, ...); errorCode, "
              "read in the catch of the refused call, is the stable code (INVALID_ARGUMENT, NOT_FITTED, ...) and lastRefusal "
              "its fields; noticeDetails says what a warning is",
    "lifetime": "a model's native memory is freed when its Lean value is dropped; an array given to a constructor is kept "
                "by the model until then",
    "function_lifetime": "nothing to free: the answers are Lean values",
    "comment": "-- %s", "make": "%s", "run": "%s", "keep": "let answer ← %s",
}


def view_entries(plans):
    """The catalog entries this package offers (views.entries), by the offer `render` uses."""
    estimators, left = lean_offered(plans)
    classes = [e for e in estimators if not e.get("named_ctor")]
    functions, functions_left = lean_functions(plans, module_namespaces(plans, classes), classes)
    CLASSES.clear()
    CLASSES.update(e["name"] for e in classes)
    _text, unmade = constructors_text(estimators, [])
    unmade = {name for name, _part, _reason in unmade}
    object_names_set(functions)
    answers = plan.object_answers(functions)
    out = views.entries(plans, {e["name"]: e for e in estimators if e["name"] not in unmade},
                        {f["path"]: f for f in functions}, left + functions_left, plan.method_bodies(functions),
                        views.object_rows(functions))
    # {(the namespace, a definition's name): its line} of the objects' file
    space, defs = "", {}
    for line in objects_text(functions, []).split("\n"):
        if line.startswith("namespace "):
            space = line[len("namespace "):]
        elif line.startswith("def "):
            defs[space, line.split(" ", 2)[1]] = line
    return [dict(entry, answers=answers, defs=defs) for entry in out]


def _view_def(where, lines, name):
    """The definition of `name` in a writer's lines: ([(binder, type, default or None)], what it answers)."""
    opening = "def %s " % name
    line = next((x for x in "\n".join(lines).split("\n") if x.startswith(opening)), None)
    if line is None:
        raise views.NoDeclaration("%s: the template wrote no def %s" % (where, name))
    rest, binders = line[len(opening):], []
    while rest.startswith("("):
        end = views.closing(rest, 1)
        binder_name, _, kind = rest[1:end].partition(" : ")
        kind, given, default = kind.partition(" := ")
        binders.append((binder_name, kind, default if given else None))
        rest = rest[end + 1:].lstrip()
    return binders, rest.lstrip(": ").rsplit(" :=", 1)[0]


def _view_signature(name, binders, answer):
    return "%s%s : %s" % (name, "".join(" (%s : %s%s)" % (n, k, "" if d is None else " := " + d) for n, k, d in binders),
                          answer)


def _view_applied(name, binders, must=()):
    """The shortest application of a definition: `name`, its binders without a default, and by name those of `must` (core
    names) that have one: a value the core refuses the absence of."""
    must = {ident(camel(n)) for n in must}
    return " ".join([name] + [n if default is None else "(%s := %s)" % (n, n) for n, _kind, default in binders
                              if default is None or n in must])


def describe_view(entry):
    """The view of one catalog entry (views.VIEW_FIELDS), its declarations read from the text the writers above give."""
    p, where, imports = entry["plan"], "lean_template: %s" % entry["path"], VIEW["import"]
    if entry["kind"] == "object":
        space = p["kind"]["methods"][0]["function"]["lean_namespace"]
        space = "Mojolearn" + ("." + space if space else "")

        def written(name):
            return _view_def(where, [entry["defs"].get((space, name), "")], name)
        new, methods = object_ident(p["name"]) + ".new", []
        binders, answer = written(new)
        for m in entry["class"]["kind"]["methods"]:
            name = "call" if m["name"] == "__call__" else ident(camel(m["name"]))
            takes, said = written("%s.%s" % (object_ident(p["makes"]), name))
            methods.append((m["name"], _view_applied("model." + name, takes[1:]), _view_signature(name, takes, said), said))
        return views.object_view(entry, imports, "let model ← " + _view_applied("%s.%s" % (space, new), binders),
                                 _view_signature("%s.%s" % (space, new), binders, answer), methods)
    if entry["kind"] == "function":
        name = ".".join(["Mojolearn"] + ([p["lean_namespace"]] if p["lean_namespace"] else []) + [p["lean_name"]])
        binders, answer = _view_def(where, function_text(p, 0), p["lean_name"])
        held = entry["answers"].get(p["path"])
        if held is not None:  # (written by `objects_text`, which answers the object that holds the outputs)
            answer = "IO %s" % object_ident(held["makes"])
        return views.view(entry, imports, calls={"call": _view_applied(name, binders, views.function_needs(p))},
                          signatures={"call": _view_signature(name, binders, answer)}, returns={"call": answer},
                          renamed={core: ident(camel(core)) for _w, core, _k, _s in p["lean_signature"]
                                   if ident(camel(core)) != camel(core) or core == "kwargs"})
    fields = {q["name"]: ident(camel(q["name"])) for q in p["params"]}
    given = "{%s}" % ("" if not any(q["required"] for q in p["params"]) else " %s " % ", ".join(
        "%s := %s" % (fields[q["name"]], fields[q["name"]]) for q in p["params"] if q["required"]))
    renamed = {core: field for core, field in fields.items() if field != camel(core)}
    if p["constructs"]:
        cls, ctor = p["named_ctor"]
        fn = def_name(camel(ctor), "the constructor")
        struct = fn[:1].upper() + fn[1:] + "Params"
        binders, answer = _view_def(where, construction_lines(p, struct, fn, p["name"], cls, p["name"], fn_doc=p["name"]),
                                    fn)
        return views.view(entry, imports, "let model ← %s.%s %s" % (cls, fn, given), renamed=renamed,
                          signatures={"construct": _view_signature("%s.%s" % (cls, fn), binders, answer)})
    name = p["name"]
    written = construction_lines(p, "Params", "new", name, name, name)
    if any(line.startswith("mojolearn_new ") for line in written):
        # (Mojolearn/Runtime.lean `mojolearn_new` expands to this one definition)
        binders, answer = [("p", "Params", "{}"), ("kwargs", "Kwargs", "#[]")], "IO %s" % name
    else:
        binders, answer = _view_def(where, written, "new")
    signatures = {"construct": _view_signature(name + ".new", binders, answer)}
    construct = "let model ← %s %s" % (_view_applied(name + ".new", binders), given)
    calls, returns = {}, {}
    slots = {m["name"]: 0 for m in p["offered_methods"]}
    for shown, m in views.shown_methods(p):
        lazy = iterated_of(p, m)
        lines = iterated_text(p, m, lazy, slots) if lazy is not None else None
        if lines is None:
            lines = rich_method_text(p, m, 0) if is_rich(m) else method_text(p, m, 0)
        binders, returns[shown] = _view_def("%s.%s" % (where, shown), lines, m["lean_name"])
        needs = [x["name"] for x in m["inputs"] + m["arrays"] + m["params"] if x["name"] and views.needed(m, x["name"])]
        calls[shown] = _view_applied("model." + m["lean_name"], binders[1:], needs)
        signatures[shown] = _view_signature(m["lean_name"], binders, returns[shown])
    return views.view(entry, imports, construct, calls, signatures, returns, renamed)


def core_header(manifest):
    """lean/c/mojolearn_core.h: the core header's model (tools/ops/gen_core_header.py `model`) rendered whole
    (constants, types and function declarations) as that generator renders src/capi/mojolearn_core.h, its estimators
    include replaced by the manifest's MOJOLEARN_SCHEMA_HASH: r_glue.api_header, the one renderer of a package's copy of
    the core header."""
    return r_glue.api_header(r_glue.core_header_model(), manifest, opening=CORE_HEAD, functions=True)
