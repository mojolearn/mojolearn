# SPDX-License-Identifier: Apache-2.0
"""THE LEAN 4 TEMPLATE (tools/ops/gen_adapters.py --lang lean; lane lean4, 2026-12-07).

Writes, from capi/mojolearn_api.json and capi/tests/conformance.json (this template opens no file):

    lean/Mojolearn/Generated.lean                    imports every part below; lists what is not offered, with why
    lean/Mojolearn/Generated/Constants.lean          the schema hash (checked when the library loads), the interface
                                                     version, the package version, the public constants by module
    lean/Mojolearn/Generated/Estimators/PartNN.lean  per estimator: a structure holding its model, a `Params`
                                                     structure (one field per Python parameter), `new`, each method,
                                                     each fitted attribute, set/get params, clone, digests, saved state
    lean/Mojolearn/Generated/Functions/PartNN.lean   the public functions, in their modules' namespaces
    lean/Mojolearn/Generated/Constructors.lean       the named constructors (C56), in their classes' namespaces
    lean/Mojolearn/Generated/Verify.lean             `verify` and `verifyCoverage` (the core verify's tables)
    lean/Tests/ConformanceGenerated.lean             the conformance cases as Lean data (lean/Tests/Main.lean replays)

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
    name is "_" before the case conversion (`SmallByteLanguageModelTrainer.parameter_registry` ->
    `SmallByteLanguageModelTrainerParameterRegistry`, `conv1.weight_` -> `conv1Weight_`): lane adapter-names, the
    one name function of every adapter (adapter_templates/names.py `ident`);
  - a module becomes a namespace in UpperCamelCase (`metrics` -> `Mojolearn.Metrics`, `models.config` ->
    `Mojolearn.Models.Config`), + "Module" where that meets an estimator or a runtime name (`runtime` ->
    `Mojolearn.RuntimeModule`);
  - a constant keeps its Python name (`Mojolearn.Astro.GM_EARTH`);
  - two names that meet in one namespace, or a name the runtime defines there, are refused (rule zero).

What is offered (lane lean4b, 2026-12-07: everything the other adapters offer): every estimator, method and function of
the manifest (`lean_offered`: the shared offer rule, then the runtime's own data LEAN_RULES, read from the plans of
plan.build_plans; this template reads no manifest entry itself), including
  - the neural surface's typed admissions (C54 array blocks, C55 tensor / tensors / state / int outputs, C59 admit
    methods, ragged / bytes / id X): `Runtime.callRich`, the block laid out in the declared order, the model's kept
    arrays where an array is declared "held";
  - the one-call construction's forms: a construction's named arrays ("construct_with"), its kept arrays
    ("held_arrays": an optimizer's params, param groups lifted by the core), a dict-delivered param, a fit-on-
    construction input (`BatchFeed.new batches`), a param grid / JSON-text param as one nested value, "lent" params;
  - named constructors (C56: `BpeTokenizer.fromRanksFile`, in Generated/Constructors.lean);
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

LANG = "lean"
PKG = "lean"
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
    "DType", "Buffer", "NDArray", "EstimatorPointed", "Estimator", "Nested", "Value", "Kwargs", "Arg", "Runtime",
    "column", "version", "verify", "verifyCoverage", "VerifyRow", "CoverageRow", "Generated", "Tests", "schemaHash",
    "load", "Tensor",
    "abiVersion", "packageVersion", "Array", "String", "Float", "FloatArray", "ByteArray", "Option", "IO", "Bool",
    "Nat", "Int", "Int64", "UInt8", "UInt32", "UInt64", "USize", "Unit", "Except", "List", "Prod", "Init", "Lean",
    "Std", "Lake", "Mojolearn"}
#: the names every estimator's namespace defines (the generated helpers and Lean's own for a structure): a method or
#: attribute of such a name is refused
ESTIMATOR_RESERVED = {
    "new", "model", "Params", "mk", "setParams", "getParam", "getParams", "clone", "digest", "trainingDigest",
    "numericModeUsed", "vendorUsed", "saveState", "loadState", "saveModel", "loadModel", "rec", "recOn", "casesOn",
    "noConfusion", "noConfusionType", "brecOn", "below", "binductionOn", "ibelow", "ctorIdx", "toCtorIdx", "injEq",
    "sizeOf_spec", "mk_injEq"}
#: the binders a generated method or function writes itself
METHOD_BINDERS = {"m", "X", "y", "kwargs", "sampleWeight", "p", "data", "bytes"}
#: the inputs the Lean runtime passes: X, y, sample_weight, and plan.KEYWORD_INPUTS as values of the call by name
LEAN_INPUTS = {"X", "y", "sample_weight"} | plan.KEYWORD_INPUTS
#: the operations a call passes a y to (capi/mojolearn_core.h: SCORE's y; TRANSFORM's y, a label transformer's)
Y_CALL_OPS = ("SCORE", "TRANSFORM")
#: a rich output's kind word (lean/c/mojolearn_lean.c RK_*, Runtime.callRich): + 16 when the output may be absent,
#: + TEXT_FORMS of a text output
RICH_KIND_CODES = {"data": 0, "array": 0, "tensor": 1, "tensors": 2, "state": 3, "int": 4, "scalar": 5, "self": 6,
                   "none": 7}
TEXT_FORMS = {"utf8": 32, "json": 32, "bool": 64}
#: X's form in a rich call (Runtime.callRich xForm): as any method's, bytes as given, token ids as given; ragged: + 2
X_FORMS = {None: 0, "core": 0, "U8": 1, "I64": 2}
#: Python's protocol methods in Lean (the manifest's "protocol"): the method's Lean name
PROTOCOL_NAMES = {"len": "size", "iter": "items", "getitem": "get", "contains": "contains", "call": "call"}
#: THE LEAN RULE DATA (docs/plans/ADAPTER_GENERATOR.md, per-language tables): what the Lean runtime offers differently
#: from plan.OFFER_RULES, read by `lean_method_reason` / `lean_estimator_reason` over the plans.
#:   inputs     the inputs a call carries (others: not offered); scalar inputs travel as keywords by name too
#:   y_ops      the operations besides FIT / PARTIAL_FIT a call passes a y to (SCORE's y; TRANSFORM's, a label
#:              transformer's)
#:   protocols  Python's protocol methods and their Lean names
#:   forms      the output forms a plain (not rich) call answers
#:   fitless    a class offered without a fit: predict-only, a named constructor's, a family of rich methods ("rich")
LEAN_RULES = {
    "inputs": LEAN_INPUTS,
    "y_ops": Y_CALL_OPS,
    "protocols": PROTOCOL_NAMES,
    "forms": ("self", "rows", "scalar", "result"),
    "fitless": "rich",
}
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
}
GENERIC_DOC = "Python's `%s.%s`: the core runs it and returns its output."


class Refused(Exception):
    """A name or value the template cannot express (listed as not offered with its reason, never dropped)."""


# ---- names


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def camel(name):
    """Lean's lowerCamelCase of a Python name: the parts between underscores joined, each after the first with its
    first letter upper-cased; leading underscores and one trailing underscore kept (`n_features_in_` ->
    `nFeaturesIn_`). A name of no parts is refused. Lane adapter-names: the name is first names.plain's (a dot of a
    scoped core name `Class.method` and any other non-identifier character "_", a lead before a digit), so a dotted
    or dashed core name gets a Lean name instead of being refused (`SmallByteLanguageModelTrainer.parameter_registry`
    -> `SmallByteLanguageModelTrainerParameterRegistry`)."""
    if not isinstance(name, str):
        raise Refused("%r is not an identifier" % (name,))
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
    expected = rule_camel(core) if cameled else core
    return "" if emitted == expected else " " + name_rule.renamed_doc(shown or core)


# ---- literals


def lean_string(text):
    """A Lean string literal: backslash, quote and control characters escaped, everything else as it is (UTF-8)."""
    out = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append("\\x%02x" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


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


def _plans_of(x):
    """The plans: `x` itself, or the plans of a manifest (a test hands the helpers a manifest)."""
    return x if "words" in x else plan.build_plans(x)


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
    if m["public"] == "check":
        return plan.method_left_reason(m)
    if m["hidden"]:
        # the adapter's own call: the one-call construction hands the kept / delivered arrays over itself
        return "the adapter's own call (a hidden method of the construction): no public method"
    if m["protocol"] and m["protocol"] not in rules["protocols"]:
        return "Python's %s protocol has no Lean form" % m["protocol"]
    if m["rich"]:
        if m["call"] == "admit":
            return plan.method_left_reason(m)
        other = [n for n in input_names(m) if n not in rules["inputs"] and n not in scalar_inputs(m)]
        if other:
            return "takes %s: no argument of the C library carries it" % ", ".join(other)
        return None
    other = [n for n in input_names(m) if n not in rules["inputs"] and n not in scalar_inputs(m)]
    if other:
        return "takes %s: no argument of the C library carries it" % ", ".join(other)
    y = next((i for i in m["inputs"] if i["name"] == "y"), None)
    if y is not None and y["class_codes"] and not y["labels"]:
        return "its y is class codes the core does not take as labels here: encoding labels is the core's"
    op = m["op"]
    if op not in ("FIT", "PARTIAL_FIT") + rules["y_ops"] and y is not None and not y["optional"]:
        return "takes y outside fit, score and transform: the C library reads a call's y for SCORE and TRANSFORM only"
    form = m["output_form"]
    if form == "self" and op not in ("FIT", "PARTIAL_FIT"):
        return "returns the model from an operation that is not a fit: the runtime has no such call"
    cf = m["call_form"] if m["call_form_known"] else form
    if form == "scalar" and op != "SCORE" and cf != "result":
        return "one number from an operation that is not SCORE: mojolearn_member_call answers a value for SCORE only"
    if form not in rules["forms"]:
        return "an output of form %s has no Lean form" % form
    return None


def lean_estimator_reason(e):
    """Why the estimator is not offered in Lean, or None: a reading of the estimator plan."""
    if e["c_pending"]:
        return "C path: %s" % e["c_pending"]
    if (e["alias_of"] and not e["public_alias"]) or not e["routed"]:
        return e["reason"]
    if e["role"] in ("spec", "splitter") or no_fit_offered(e):
        return None
    fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
    if fit is None:
        return "no fit method"
    if e["construct_input"]:
        return None   # its constructor takes the data (or the input's items) and fits in the same call
    why = lean_method_reason(fit)
    return "fit %s" % why if why else None


def no_fit_offered(e):
    """A class offered without a fit (LEAN_RULES "fitless" "rich": plan.offered_without_fit): "predict_only" (made from a
    saved model's fields), a named constructor (C56), a family of typed admissions with no fit (an ops Session, a block,
    a tokenizer)."""
    if e["predict_only"] or e["constructs"]:
        return True
    methods = e["methods"]
    return not any(m["name"] == "fit" for m in methods) and any(m["rich"] for m in methods)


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


def lean_offered(plans):
    """(estimators, left): the estimators Lean offers, each with `offered_methods` (with their Lean names), and
    `offered_attributes`; every estimator, method and attribute left out with its reason."""
    out, left = [], []
    seen = set()
    for e in _plans_of(plans)["estimators"]:
        why = lean_estimator_reason(e)
        name = e["name"]
        if why is None and e["constructs"]:
            # C56: a named constructor ("BpeTokenizer.from_ranks_file") is no type of its own: a static constructor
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
        taken = set(ESTIMATOR_RESERVED)
        methods, attrs, has_fit = [], [], False
        for m in e["methods"]:
            if m["name"] == "fit" and e["construct_input"]:
                has_fit = True   # its constructor takes the data and fits (`new (data : NDArray)`)
                continue
            why = lean_method_reason(m)
            lname = None
            if why is None:
                try:
                    if m["protocol"]:
                        lname = LEAN_RULES["protocols"][m["protocol"]]
                    else:
                        lname = def_name(camel(m["public"]), "the method")
                    if lname in taken:
                        raise Refused("the name %s is taken in %s's namespace" % (lname, name))
                    method_binders(m)
                    if m["rich"] or block_keywords(m):
                        rich_outputs_literal(m)
                except Refused as r:
                    why = "Lean: %s" % r
            if why:
                left.append((name, m["name"], why))
                continue
            taken.add(lname)
            methods.append(dict(m, lean_name=lname))
            if m["name"] == "fit":
                has_fit = True
        if not has_fit and e["role"] not in ("spec", "splitter") and not no_fit_offered(e):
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
                    if lname in taken:
                        raise Refused("the name %s is taken in %s's namespace" % (lname, name))
                except Refused as r:
                    why = "Lean: %s" % r
            if why:
                left.append((name, a["name"], why))
                continue
            taken.add(lname)
            attrs.append(dict(a, lean_name=lname))
        out.append(dict(e, offered_methods=methods, offered_attributes=attrs, lean_taken=taken))
    return out, left


def method_binders(m):
    """The Lean binders of a method's arguments in order (the name rule; two that meet are refused): its inputs (X, y,
    sampleWeight, the keyword and scalar inputs), its arrays (a rich method's, not the held ones) and its keywords."""
    binders = []
    seen = {"m", "kwargs"}   # the wrapper's own binders (its locals end in "_")
    names = [camel(n) if n not in ("X", "y") else n for n in input_names(m)]
    names += [camel(a["name"]) for a in m["arrays"] if not a["held"] and not a["held_by"]]
    names += [camel(q["name"]) for q in m["params"]]
    for c in names:
        if c in seen:
            raise Refused("its argument %s meets another argument or a name the wrapper uses" % c)
        ident(c)
        seen.add(c)
        binders.append(c)
    return binders


# ---- namespaces of the modules


def module_namespaces(plans, estimators):
    """{Python module: its Lean namespace under Mojolearn, or a Refused} (the name rule)."""
    plans = _plans_of(plans)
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


def method_container(m):
    """Lane forms-b (plan.container_of): the container of a method's ONE output (Session.shape a tuple of ints,
    learning_rates a list), or None."""
    outs = m["outputs"]
    if len(outs) == 1 and outs[0]["container_form"] and not outs[0]["container_form"]["split_by"]:
        return outs[0]["container_form"]
    return None


def contained(cf, expr):
    """`expr` (a Value) in the container `cf` (Runtime.contain: a tuple / list of typed items, rows one per row)."""
    return "Runtime.contain %s %s %s (%s)" % (lean_string(cf["container"]), lean_strings(cf["item_types"]),
                                             "true" if cf["rows"] else "false", expr)


def attribute_container(cf, expr):
    """An attribute read `expr` in its container: a dict keyed by another attribute's values (Runtime.containDict, the
    keys read beside it), a CSR record (Runtime.csrRecord, its shape from the named attributes, "rows" the count indptr
    gives), else a tuple / list (`contained`)."""
    if cf["container"] == "dict" and cf["keys_from"]:
        return "Runtime.containDict %s (← Runtime.attr m.model %s 0) (%s)" % (
            lean_strings(cf["item_types"]), lean_string(cf["keys_from"]), expr)
    if cf["container"] == "csr":
        dims = []
        for s in (list(cf["csr_shape"]) + ["rows", "rows"])[:2]:
            dims.append("Option.none" if s == "rows" else
                        "(Runtime.natOf (← Runtime.attr m.model %s 0))" % lean_string(s))
        return "Runtime.csrRecord %s %s (%s)" % (dims[0], dims[1], expr)
    if cf["container"] == "rows_tuple":
        return expr  # (lane wiring-rows: Python's tuple of row arrays; Lean keeps the read, its shape the core's)
    return contained(cf, expr)


def method_doc(e, m):
    pname = m["public"]
    # (lane adapter-split-key: a split method carries the SPLIT rule's words, plan.split_doc)
    split = (" " + plan.split_doc(plan.split_by_attribute(m))) if plan.split_by_attribute(m) else ""
    # (lane adapter-names: a renamed method's doc gives its core name)
    note = "" if m.get("protocol") or not m.get("lean_name") else renamed_note(
        pname, m["lean_name"], shown="%s.%s" % (e["name"], m["name"]))
    return doc(METHOD_DOCS.get(pname, GENERIC_DOC % (e["name"], pname)) + method_forms_doc(m) + table_doc(e, m) + split
               + note)


def table_doc(e, m):
    """Lane forms-c (plan `x_table`, `text_x`, TABLE_FORM "lean"): X is an `NDArray`, and a `Table` is one (`Coe`:
    `Table.toNDArray`, Runtime.lean), so every method whose X may be a table takes it as it is; the doc says so where
    the estimator's family reads text and categorical columns (GradientBoosting's cat_features)."""
    if m.get("x_table") and e.get("text_x"):
        return " `X` may be a `Table`: numbers, texts and categorical codes by column (`cat_features`)."
    return ""


def method_forms_doc(m):
    """Lane forms-b round 2 (wiring-core's method keys): what the method also takes, in Lean's words."""
    extra = ""
    if m.get("x_rank4"):
        # "x_rank4" (MOJOLEARN_INPUT_X4): a rank-4 NDArray is the core's n x (c * h * w) C-order matrix as it is
        extra += " `X` may be images: an NDArray of shape #[n, c, h, w]."
    if m.get("fit_keywords_of"):
        extra += " Other `kwargs` are the fit keywords of the estimator given as `%s`." % m["fit_keywords_of"]
    if isinstance(m.get("exog_rows"), dict):
        extra += " `exog` as Python takes it: #[n_obs], #[n_obs, n_exog], #[series, n_obs] or #[series, n_obs, n_exog]."
    return extra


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
    if "y" in names and (fit or op in Y_CALL_OPS):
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
                args.append("(%s : Arg := .unset)" % n)
                given.append('("%s", %s)' % (n, n))
    for n in scalar_inputs(m):
        # a scalar argument (steps / h / start / end) travels as a keyword by name
        c = ident(camel(n))
        args.append("(%s : Arg := .unset)" % c)
        given.append("(%s, %s)" % (lean_string(n), c))
    arrays_kw = block_keywords(m)
    for q in m["params"]:
        c = ident(camel(q["name"]))
        if q["array_block"]:
            # a keyword array (eval_set: each (X_val, y_val) pair's arrays in order): the rich call's block
            args.append("(%s : Array NDArray := #[])" % c)
            continue
        args.append("(%s : Arg := .unset)" % c)
        given.append("(%s, %s)" % (lean_string(q["name"]), c))
    args.append("(kwargs : Kwargs := #[])")
    kw = "(Runtime.given #[%s] kwargs)" % ", ".join(given) if given else "kwargs"
    call = "Runtime.call m.model %d %s %s %s %s %s" % (slot, lean_string(m["name"]), x_arg, y_arg, w_arg, kw)
    if arrays_kw:
        blk = " ++ ".join("Runtime.blockMany %s %s" % (lean_string(q["name"]), ident(camel(q["name"])))
                          for q in arrays_kw)
        rich = "Runtime.callRich m.model %d %s %s %s %s 0 #[] %s blk_ %s" % (
            slot, lean_string(m["name"]), x_arg, y_arg, w_arg, kw, rich_outputs_literal(m))
        call = "(let blk_ := %s; if blk_.isEmpty then %s else %s)" % (blk, call, rich)
    form = m["output_form"]
    pre = exog_lines(m, y_arg) if "exog" in names else []
    if m["protocol"] == "len":
        return [doc("Python's `len(%s)`: the number of items." % e["name"]),
                "def size %s : IO Nat := do" % " ".join(args)] + pre + [
                "  return (← (← %s).toFloat).toUInt64.toNat" % call]
    if fit and form == "self" and not m["fit_output"] and len(m["outputs"]) <= 1:
        return [method_doc(e, m),
                "def %s %s : IO Unit := do" % (m["lean_name"], " ".join(args))] + pre + [
                "  let _ ← %s" % call]
    cf = method_container(m)
    if cf:
        # lane forms-b (plan.container_of): the one output in its container (Runtime.contain)
        return [method_doc(e, m),
                "def %s %s : IO Value := do" % (m["lean_name"], " ".join(args))] + pre + [
                "  return %s" % contained(cf, "← %s" % call)]
    sb = plan.split_by_attribute(m)
    if sb:
        # lane adapter-split-key (plan.py SPLIT rule, one for every adapter): one array for one output, else Python's
        # list of one (n, k_j) array per output, k_j the values of the named attribute read from the core
        # (Runtime.split)
        return [method_doc(e, m),
                "def %s %s : IO Value := do" % (m["lean_name"], " ".join(args))] + pre + [
                "  Runtime.split m.model (← %s) %s" % (call, lean_string(sb))]
    if pre:
        return [method_doc(e, m),
                "def %s %s : IO Value := do" % (m["lean_name"], " ".join(args))] + pre + ["  %s" % call]
    return [method_doc(e, m),
            "def %s %s : IO Value :=" % (m["lean_name"], " ".join(args)),
            "  %s" % call]


def exog_lines(m, y_arg):
    """Lane forms-b round 2 (wiring-core's "exog_rows"): the line that lays a given exog out as the C form's rows
    (Runtime.exogFrom: Python's _exog_array rules, a change of shape only), the series count from y or from the named
    fitted attribute (read only when exog is given); [] for a method without the key."""
    er = m.get("exog_rows") if isinstance(m.get("exog_rows"), dict) else None
    if not er:
        return []
    src = er.get("series_from") or "y"
    series = ("(pure (Runtime.seriesOfNd %s))" % y_arg) if src == "y" else (
        "(Runtime.seriesOf <$> Runtime.attr m.model %s 0)" % lean_string(src))
    return ["  let exog ← Runtime.exogFrom exog %s" % series]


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
        word += TEXT_FORMS.get(o.get("text") or "", 0)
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
        pos.setdefault(n if n in ("X", "y") else ident(camel(n)), k)
    first = {"X", "y", "sampleWeight"} | {ident(camel(a["name"])) for a in m["arrays"] if a["variadic"]}

    def key(item):
        k, text = item
        name = text[1:].split(" :", 1)[0]
        if name in pos:
            return (1, pos[name], k)
        return (0 if name in first else 2, 0, k)

    return [t for _, t in sorted(enumerate(binders), key=key)]


def rich_method_text(e, m, slot):
    """A method of the neural surface's typed forms: its inputs (X in its form, y, sample weights), its arrays in the
    declared order (each NDArray; an optional one an Option; a variadic one an Array; a method whose arrays are named
    takes (name, NDArray) pairs), its keywords (Args), ONE Runtime.callRich with the block laid out in the declared order
    (the model's kept arrays where an array is declared "held") and the outputs' kind words."""
    names = {i["name"]: i for i in m["inputs"]}
    args = ["(m : %s)" % e["name"]]
    x_form = X_FORMS.get(m["x_dtype"], 0) + (2 if m["ragged"] else 0)
    if m["ragged"] and x_form == 2:
        x_form = 4   # ragged without a byte form: int64 ids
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
            held_by.append((local, ident(camel(a["held_by"]))))
            continue
        c = ident(camel(a["name"]))
        if named:
            args.append("(%s : Array (String × NDArray) := #[])" % c)
            blocks.append("Runtime.blockNamed %s" % c)
        elif a["variadic"]:
            args.append("(%s : Array NDArray := #[])" % c)
            blocks.append("Runtime.blockMany %s %s" % (key, c))
        elif a["optional"]:
            args.append("(%s : Option NDArray := Option.none)" % c)
            blocks.append("Runtime.blockOpt %s %s" % (key, c))
        else:
            args.append("(%s : NDArray)" % c)
            blocks.append("Runtime.blockOne %s %s" % (key, c))
    given = []
    for n in [n for n in names if n in plan.KEYWORD_INPUTS] + scalar_inputs(m):
        c = ident(camel(n))
        if n == "exog":
            args.append("(exog : Option NDArray := Option.none)")
            given.append('("exog", Runtime.opt exog)')
        else:
            args.append("(%s : Arg := .unset)" % c)
            given.append("(%s, %s)" % (lean_string(n), c))
    for q in m["params"]:
        c = ident(camel(q["name"]))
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
    if "exog" in names:
        body += exog_lines(m, y_arg)  # (lane forms-b round 2: "exog_rows")
    if m["protocol"] == "len":
        return [doc("Python's `len(%s)`: the number of items." % e["name"]),
                "def size %s : IO Nat := do" % " ".join(args)] + body + [
                "  return (← (← %s).toFloat).toUInt64.toNat" % call]
    cf = method_container(m)
    if cf:
        # lane forms-b (plan.container_of): the one output in its container (Runtime.contain)
        call = "return %s" % contained(cf, "← %s" % call)
    return [method_doc(e, m),
            "def %s %s : IO Value := do" % (m["lean_name"], " ".join(args))] + body + ["  %s" % call]


def construction_lines(e, struct, fn, entry, ret, what, fn_doc=None):
    """A construction's `Params` structure (`struct`), its `toArgs`, and its constructor `fn` returning `ret`: ONE
    Runtime.constructWith of `entry` with the construction's forms laid out (the manifest says which): a
    "construct_with" param's named arrays and a dict-delivered param's arrays in the block, the kept arrays ("held"),
    a fit-on-construction input, a param grid / JSON-text param as one nested value, the "lent" params. A class of none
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
    lent = e["lent_params"]
    out.append("def %s %s(p : %s := {}) (kwargs : Kwargs := #[]) : IO %s := do" % (fn, head, struct, ret))
    out += lets
    if not blocks and held_p is None and not lent:
        out.append("  return ⟨← Runtime.construct %s (Runtime.given %s kwargs) %s⟩" % (lean_string(entry), args,
                                                                                    data_arg))
    else:
        held_v = "(Runtime.argValue p.%s)" % ident(camel(held_p["name"])) if held_p is not None else ".none"
        out.append("  return ⟨← Runtime.constructWith %s (Runtime.given %s kwargs) %s (%s) %s %s %d #[%s]⟩" % (
            lean_string(entry), args, data_arg, " ++ ".join(blocks) if blocks else "#[]", held_v,
            lean_string(held_p["name"] if held_p is not None else ""), 1 if lift else 0,
            ", ".join(lean_string(n) for n in lent)))
    out.append("")
    return out


def for_in_lines(e, methods):
    """Lean's `for x in model do` where the manifest marks __len__ and __getitem__ (an index keyword first): each item
    is the core's answer of `get i` (a driver loop over the items, as Python's iteration by index)."""
    size = next((m for m in methods if m.get("protocol") == "len"), None)
    get = next((m for m in methods if m.get("protocol") == "getitem"), None)
    if size is None or get is None or input_names(get) or get.get("arrays") or not get.get("params"):
        return []
    name = e["name"]
    return [doc("`for item in model do`: each item is `model.get i`, i from 0 below `model.size`."),
            "instance : ForIn IO %s Value where" % name,
            "  forIn g b f := do",
            "    let n ← g.size",
            "    let mut acc := b",
            "    for i in [0:n] do  -- driver-loop: over the items",
            "      match ← f (← g.get (Runtime.intArg i)) acc with",
            "      | .done a => return a",
            "      | .yield a => acc := a",
            "    return acc", ""]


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
    out = ["/-- %s\n\n%s -/" % (doc_text(e.get("doc") or name), doc_text(summary)),
           "structure %s where" % name,
           "  /-- The core's state of this model (the dynamic `Estimator` API reads it too). -/",
           "  model : Estimator", "",
           "instance : Coe %s Estimator := ⟨%s.model⟩" % (name, name), "",
           "namespace %s" % name, ""]
    out += construction_lines(e, "Params", "new", name, name, name)
    slot = first_slot
    for m in methods:
        out += rich_method_text(e, m, slot) if is_rich(m) else method_text(e, m, slot)
        out.append("")
        slot += 1
    for a in attrs:
        shape = a.get("shape")
        out.append(doc("%s (Python's `%s`%s.)%s" % (
            a.get("doc") or "", a["name"], ", shape %s" % shape if shape else "",
            renamed_note(a["name"], a["lean_name"]))))
        read = "Runtime.attr m.model %s %d" % (lean_string(a["name"]), 1 if a.get("result") else 0)
        cf = a["container_form"]
        if cf:
            # lane forms-b (plan.container_of): the read in its container (Runtime.contain / containDict / csrRecord)
            out += ["def %s (m : %s) : IO Value := do" % (a["lean_name"], name),
                    "  return %s" % attribute_container(cf, "← %s" % read)]
        else:
            out.append("def %s (m : %s) : IO Value := %s" % (a["lean_name"], name, read))
        out.append("")
    out += for_in_lines(e, methods)
    out += [doc("scikit-learn's `set_params`: the given fields replace the model's own (a fit is kept where the core can "
                "carry it)."),
            "def setParams (m : %s) (p : Params := {}) (kwargs : Kwargs := #[]) : IO Unit :=" % name,
            "  Runtime.setParams m.model (Runtime.given p.toArgs kwargs)", "",
            doc("scikit-learn's `get_params()[key]`, by Python name."),
            "def getParam (m : %s) (key : String) : IO Value := m.model.getParam key" % name, "",
            doc("scikit-learn's `get_params(deep)`."),
            "def getParams (m : %s) (deep : Bool := true) : IO (Array (String × Value)) := m.model.getParams deep"
            % name, "",
            doc("scikit-learn's `clone`: a new unfitted `%s` with the same parameters." % name),
            "def clone (m : %s) : IO %s := do return ⟨← m.model.clone⟩" % (name, name), "",
            doc("The fitted digest (64 hex digits): the same on every device in identical mode."),
            "def digest (m : %s) : IO String := m.model.digest" % name, "",
            doc("The digest of the training records."),
            "def trainingDigest (m : %s) : IO String := m.model.trainingDigest" % name, "",
            doc("'identical' or 'fast': the numeric mode the model runs in."),
            "def numericModeUsed (m : %s) : IO String := m.model.numericModeUsed" % name, "",
            doc("'cpu', 'metal', 'cuda' or 'hip': the vendor the model runs on."),
            "def vendorUsed (m : %s) : IO String := m.model.vendorUsed" % name, "",
            doc("The model's whole state (fitted or not) as bytes, for `loadState`."),
            "def saveState (m : %s) : IO ByteArray := m.model.saveState" % name, "",
            doc("A `%s` from `saveState`'s bytes (refused for another class)." % name),
            "def loadState (bytes : ByteArray) : IO %s := do return ⟨← Estimator.loadState bytes %s⟩" % (
                name, lean_string(name)), ""]
    if e["model_file_stated"] is not False:
        out += [doc("The model file bytes (the format Python's `save` writes)."),
                "def saveModel (m : %s) : IO ByteArray := m.model.saveModel" % name, "",
                doc("A fitted `%s` from model file bytes (refused for another class)." % name),
                "def loadModel (bytes : ByteArray) : IO %s := do return ⟨← Estimator.loadModel bytes %s⟩" % (
                    name, lean_string(name)), ""]
    out += ["end %s" % name, ""]
    return out, slot


def part_header(what):
    return ["-- SPDX-License-Identifier: Apache-2.0", HEAD, "-- %s" % what, REGEN, "import Mojolearn.Runtime", "",
            "namespace Mojolearn", ""]


def constructors_text(estimators, eparts):
    """(Generated/Constructors.lean, left): every named constructor (C56) as a static constructor in its class's
    namespace (`BpeTokenizer.fromRanksFile`): its own `<Name>Params` and ONE construction by the entry's name
    ("BpeTokenizer.from_ranks_file"), wrapped as the class. A constructor of a class Lean does not offer, or whose name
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
    for f in _plans_of(plans)["functions"]:
        path = f["path"] or f["name"]
        try:
            if f["c_pending"]:
                raise Refused("C path: %s" % f["c_pending"])
            # (the source argument and what it fills, from every array and value: the plan's filled_all)
            filled = f["filled_all"]
            if filled and (len(filled[1]) != 1 or len(filled[2]) != 1):
                raise Refused("it fills %s / %s from %s: one array list and one text expected" % (
                    filled[1], filled[2], filled[0]))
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
                    kind = ("named" if a["named"] else "list") if a["list"] else (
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
                if c in binders or c == "kwargs":
                    raise Refused("two arguments are %s in Lean" % c)
                binders.add(c)
        except Refused as r:
            left.append((path, None, str(r) if str(r).startswith("C path") else "Lean: %s" % r))
            continue
        names[lname] = path
        left += notes
        out.append(dict(f, lean_namespace=ns, lean_name=lname, lean_signature=sig, lean_filled=filled))
    return out, left


def text_forms_literal(f):
    """The function's text outputs as (name, form word) (Runtime.textForms: 32 utf8 / json, 64 bool), or None."""
    # (lane forms-b round 2: the plan's `text_outputs`, which leave out a scalar I64 flag's "bool" (`bool_outputs`,
    # Runtime.boolsOf) and read json_tuple as json; a test's raw function without the key reads its outputs)
    pairs = f["text_outputs"] if "text_outputs" in f else [
        (o["name"], o["text"]) for o in f.get("outputs") or [] if o.get("text")]
    forms = [(n, TEXT_FORMS[t]) for n, t in pairs if t in TEXT_FORMS]
    if not forms:
        return None
    return "#[%s]" % ", ".join("(%s, %d)" % (lean_string(n), w) for n, w in forms)


def function_text(f, slot):
    args, arrays, values = [], [], []
    shown = []
    source = None
    for what, pname, kind, spec in f["lean_signature"]:
        c = ident(camel(pname))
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
                args.append("(%s : Array (String × NDArray))" % c)
                arrays.append(("named", pname, c))
                shown.append("`%s` (named arrays, %s)" % (camel(pname), dt))
            elif kind == "list":
                args.append("(%s : Array NDArray)" % c)
                arrays.append(("list", pname, c))
                shown.append("`%s` (a list of arrays, %s)" % (camel(pname), dt))
            elif kind == "required":
                args.append("(%s : NDArray)" % c)
                arrays.append(("one", pname, "(Option.some %s)" % c))
                shown.append("`%s` (%s)" % (camel(pname), dt))
            else:
                args.append("(%s : Option NDArray := Option.none)" % c)
                arrays.append(("one", pname, c))
                shown.append("`%s` (%s, optional)" % (camel(pname), dt))
        else:
            args.append("(%s : Arg%s)" % (c, "" if kind == "required" else " := .unset"))
            values.append("(%s, %s)" % (lean_string(pname), c))
    args.append("(kwargs : Kwargs := #[])")
    singles = "#[%s]" % ", ".join("(%s, %s)" % (lean_string(n), e) for k, n, e in arrays if k == "one")
    lists = ["%s.map (fun a => (%s, Option.some a))" % (e, lean_string(n)) for k, n, e in arrays if k == "list"]
    lists += ["Runtime.listNamed %s %s" % (lean_string(n), e) for k, n, e in arrays if k == "named"]
    lists += ["Runtime.parts %s" % e for k, n, e in arrays if k == "parts"]
    arr = " ++ ".join([singles] + lists) if lists else singles
    kw = "(Runtime.given #[%s] kwargs)" % ", ".join(values) if values else "kwargs"
    outs = [o["name"] for o in f.get("outputs") or []]
    text = f.get("doc") or f["path"]
    if shown:
        text += " Arrays: %s." % ", ".join(shown)
    text += " Python's `%s`; returns its output%s.%s" % (
        f["path"], " (several: `Value.fields` by name: %s)" % ", ".join(outs) if len(outs) > 1 else "",
        renamed_note(f["name"], f["lean_name"], shown=f["path"]))   # (lane adapter-names: a renamed function)
    if f.get("lean_filled"):
        src, farrays, fparams = f["lean_filled"]
        call = "Runtime.functionFilled %d %s %s %s %s %s %s" % (
            slot, lean_string(f["path"]), lean_string(src), lean_string(farrays[0]), lean_string(fparams[0]),
            source, kw)
    elif f["by_key_outputs"] or f["follows"]:
        # adapters4: an output of one RESULT field per key (genfix4 G4-1, a Value.fields by key) or one allocated in its
        # input's float64 dtype (wire6 W6-6, matmul's product)
        call = "Runtime.functionShaped %d %s (%s) %s %s #[%s]" % (
            slot, lean_string(f["path"]), arr, kw, lean_string((f["by_key_outputs"] or [""])[0]),
            ", ".join("(%s, %s)" % (lean_string(o), lean_string(i)) for o, i in f["follows"]))
    else:
        call = "Runtime.function %d %s (%s) %s" % (slot, lean_string(f["path"]), arr, kw)
    states = outputs_states(f, kw)
    if states:
        # lane forms-b round 2 ("state_family" / "handle_family"): answered states as models that own them
        call = "(%s =<< %s)" % (states, call)
    if f["bool_outputs"]:
        # lane forms-b round 2 (plan "bool_outputs"): scalar I64 flags as Lean's Bool
        call = "(Runtime.boolsOf %s <$> %s)" % (lean_strings(f["bool_outputs"]), call)
    shaped = outputs_shaping(f)
    if shaped:
        # lane forms-b (plan.container_of): outputs in their containers, or cut by their lengths outputs
        call = "(%s <$> %s)" % (shaped, call)
    forms = text_forms_literal(f)
    if forms:
        return [doc(text),
                "def %s %s : IO Value := do" % (f["lean_name"], " ".join(args)),
                "  return Runtime.textForms %s (← %s)" % (forms, call), ""]
    return [doc(text),
            "def %s %s : IO Value :=" % (f["lean_name"], " ".join(args)),
            "  %s" % call, ""]


def outputs_shaping(f):
    """Lane forms-b (plan.container_of on a function's outputs): `Runtime.shapeOutputs splits containers`, a pure
    function of the call's answer, or None when no output has a container: each (output, lengths output, minus) cut, each
    other (output, container, item types, rows) contained."""
    splits, conts = [], []
    for o in f.get("outputs") or []:
        cf = o.get("container_form")
        if not cf:
            continue
        if cf["split_by"]:
            # (round 2, "split_ends": the marks are lengths 0, each item's end 1, CSR offsets 2: Runtime.lengthsOf)
            marks = {True: 1, "offsets": 2}.get(o.get("split_ends"), 0)
            splits.append("(%s, %s, %d, %d)" % (lean_string(o["name"]), lean_string(cf["split_by"]),
                                                int(o.get("split_minus") or 0), marks))
        else:
            conts.append("(%s, %s, %s, %s)" % (lean_string(o["name"]), lean_string(cf["container"]),
                                               lean_strings(cf["item_types"]), "true" if cf["rows"] else "false"))
    if not splits and not conts:
        return None
    return "Runtime.shapeOutputs (#[%s] : Array (String × String × Int × Nat)) (#[%s] : Array (String × String × " \
           "Array String × Bool))" % (", ".join(splits), ", ".join(conts))


def outputs_states(f, kw):
    """Lane forms-b round 2 (wiring-core's "state_family" and "handle_family" + "given_param"): `Runtime.functionStates
    states handles <kw>` (an IO function of the call's answer; `kw` the call's named values, where a given param is
    found), or None when no output answers a state."""
    states = ["(%s, %s)" % (lean_string(o["name"]), lean_string(o["state_family"]))
              for o in f.get("outputs") or [] if o.get("state_family")]
    handles = ["(%s, %d, %s)" % (lean_string(o["name"]), int(o["handle_family"]), lean_string(o.get("given_param") or ""))
               for o in f.get("outputs") or [] if "handle_family" in o]
    if not states and not handles:
        return None
    return "Runtime.functionStates (#[%s] : Array (String × String)) (#[%s] : Array (String × Int64 × String)) %s" % (
        ", ".join(states), ", ".join(handles), kw)


def function_parts(functions):
    parts = {}
    slot = 0
    for k in range(0, len(functions), FUNCTIONS_PER_FILE):
        out = ["-- SPDX-License-Identifier: Apache-2.0", HEAD,
               "-- The functions %d .. %d of the offered ones, each in its module's namespace." % (
                   k, min(k + FUNCTIONS_PER_FILE, len(functions)) - 1), REGEN, "import Mojolearn.Runtime", ""]
        current = None
        for f in functions[k:k + FUNCTIONS_PER_FILE]:
            ns = "Mojolearn" + ("." + f["lean_namespace"] if f["lean_namespace"] else "")
            if ns != current:
                if current:
                    out += ["end %s" % current, ""]
                out += ["namespace %s" % ns, ""]
                current = ns
            out += function_text(f, slot)
            slot += 1
        if current:
            out += ["end %s" % current, ""]
        parts["Functions.Part%02d" % (k // FUNCTIONS_PER_FILE)] = "\n".join(out)
    return parts


# ---- the constants


def constants_text(plans, namespaces, functions, estimators):
    plans = _plans_of(plans)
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
    verify = _plans_of(plans)["verify"]   # the plan's verify tables, None without them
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
                "last place first. Only \"matched\" is a pass: an \"owed\" lane has no recorded reference yet."),
            "def verify (tamper : Bool := false) : IO (Array VerifyRow) := do",
            "  let v ← Runtime.verify 0 (if tamper then %d else 0)" % int(verify["tamper"])]
    out += reader("VerifyRow", report, False)
    out.append("")
    if coverage:
        out += [doc("Which estimators and functions the verify covers: whether each has a lane, a fixture, a digest "
                    "and a recorded reference, and why it has no lane."),
                "def verifyCoverage : IO (Array CoverageRow) := do",
                "  let v ← Runtime.verify 1 0"]
        out += reader("CoverageRow", coverage, True)
        out.append("")
    out += ["end Mojolearn", ""]
    return "\n".join(out)


# ---- the conformance cases (lean/Tests/ConformanceGenerated.lean)


WHOLE_SKIPS = ("c_pending", "unrouted", "spec", "nested", "own_smoke")


def case_value(kind, value):
    """A conformance value as a `Value` literal (plan.stated_value reads it as its kind first)."""
    v, why = plan.stated_value(kind, value)
    if why:
        raise Refused(why)
    if kind in ("None", "none"):
        return "Value.none"
    if kind == "int":
        return "Value.int %s" % lean_int(int(v))
    if kind == "float":
        return "Value.float %s" % lean_float(v)
    if kind == "bool":
        return "Value.bool %s" % ("true" if v else "false")
    if kind == "str":
        return "Value.text %s" % lean_string(v)
    if kind == "numbers":
        return "Value.numbers ⟨#[%s]⟩" % ", ".join(lean_float(x) for x in v)
    if kind == "texts":
        return "Value.texts #[%s]" % ", ".join(lean_string(x) for x in v)
    if kind == "integers":
        return "Value.integers #[%s]" % ", ".join(lean_int(int(x)) for x in v)
    if v and isinstance(v[0], list):
        rows, width = len(v), len(v[0])
        if not all(isinstance(r, list) and len(r) == width and all(_number(x) for x in r) for r in v):
            raise Refused("an array value that is no matrix of numbers")
        return "Value.array (NDArray.ofFloatArray ⟨#[%s]⟩ #[%d, %d])" % (
            ", ".join(lean_float(x) for r in v for x in r), rows, width)
    if not all(_number(x) for x in v):
        raise Refused("an array value that is no vector of numbers")
    return "Value.array (NDArray.vector #[%s])" % ", ".join(lean_float(x) for x in v)


def kwargs_literal(entries):
    return "#[%s]" % ", ".join("(%s, %s)" % (lean_string(c["param"]), case_value(c["kind"], c.get("value")))
                               for c in entries)


#: THE TEST STRUCTURES' FIELDS (lane adapter-names): (core name, Lean type) in order; each field's Lean name is the
#: name rule's (`case_field`: lowerCamelCase, «» for a keyword), never fixed text, so a field cannot be a keyword
#: written bare (SplitCase's attribute, a keyword, is the field counts_attribute: lean/Tests/Main.lean reads
#: `countsAttribute`)
CASE_STRUCTS = {
    "Fixture": [("rows", "Nat"), ("cols", "Nat"), ("x", "Array Float"), ("y", "Array Float"),
                ("y_codes", "Array Int64")],
    "Case": [("estimator", "String"), ("fixture", "String"), ("construct", "Kwargs"), ("fit_keywords", "Kwargs"),
             ("refusal", "Option (String × Value × String × String)"), ("unknown_keyword", "String"),
             ("labels", "Bool"), ("digest", "Bool"), ("fit_form", "String"), ("before_fit", "Bool"),
             ("gpu_only", "Bool")],
    "SplitCase": [("estimator", "String"), ("method", "String"), ("rows", "Nat"), ("cols", "Nat"), ("outputs", "Nat"),
                  ("counts", "Array Nat"), ("counts_attribute", "String"),
                  # lane fault-arms (2026-12-09): a META's nested base (its param and class, "" none) and whether a
                  # one-output fit is compared (split_cases "nested" / "whole")
                  ("nested_param", "String"), ("nested", "String"), ("whole", "Bool"), ("x", "Array Float"),
                  ("y", "Array Float")],
}


def case_field(core):
    """A test structure's field name (the name rule, names.ident kind "case_field")."""
    return ident(camel(core), "case_field")


#: every test structure field's Lean name by its core name (one name per core name in every structure)
CASE_FIELD = {core: case_field(core) for fields in CASE_STRUCTS.values() for core, _ in fields}


def case_fields(struct):
    """The structure's field lines."""
    return ["  %s : %s" % (CASE_FIELD[core], typ) for core, typ in CASE_STRUCTS[struct]]


def case_record(struct, values, breaks=()):
    """`{ field := value, ... }` of `struct`, values in field order, a line break before each index of `breaks`."""
    items = ["%s := %s" % (CASE_FIELD[core], v) for (core, _), v in zip(CASE_STRUCTS[struct], values)]
    text = "  { "
    for k, item in enumerate(items):
        if k:
            text += ",\n    " if k in breaks else ", "
        text += item
    return text + " }"


def conformance_text(conformance, plans):
    plans = _plans_of(plans)
    estimators, _ = lean_offered(plans)
    served = {e["name"] for e in estimators if not e.get("named_ctor")}
    reasons = {e["name"]: lean_estimator_reason(e) for e in plans["estimators"]}
    for e in estimators:
        if e.get("named_ctor"):
            reasons[e["name"]] = "a named constructor (a static constructor of %s): no case of its own" % e["named_ctor"][0]
    fixtures = conformance.get("fixtures") or {"shared": conformance.get("fixture") or {}}
    out = ["-- SPDX-License-Identifier: Apache-2.0",
           "-- GENERATED by tools/ops/gen_adapters.py --lang lean from capi/tests/conformance.json; do not edit.",
           "-- The language-neutral conformance cases as Lean data; lean/Tests/Main.lean replays them.",
           "import Mojolearn", "", "namespace Mojolearn.Tests", "",
           "/-- A case's fixture: rows x cols of X (row-major), y, and y as class codes. -/",
           "structure Fixture where"] + case_fields("Fixture") + [
           "  deriving Inhabited", "",
           "/-- One estimator's case (capi/tests/conformance.json). -/",
           "structure Case where"] + case_fields("Case") + [
           "  deriving Inhabited", "",
           "def conformanceSchemaHash : UInt64 := %d" % (int(conformance.get("schema_hash", 0)) % 2 ** 64), ""]
    F = CASE_FIELD
    fx_lines = []
    for k, fx in fixtures.items():
        try:
            fx_lines.append("  (%%s, { %s := %%d, %s := %%d, %s := #[%%s], %s := #[%%s], %s := #[%%s] })" % (
                F["rows"], F["cols"], F["x"], F["y"], F["y_codes"]) % (
                lean_string(k), int(fx.get("rows", 0)), int(fx.get("cols", 0)),
                ", ".join(lean_float(v) for v in fx.get("x") or [] if _number(v)),
                ", ".join(lean_float(v) for v in fx.get("y") or [] if _number(v)),
                ", ".join(lean_int(int(v)) for v in fx.get("y_codes") or [] if _number(v))))
        except (Refused, TypeError, ValueError):
            continue
    out += ["def fixtures : Array (String × Fixture) := #[", ",\n".join(fx_lines), "]", ""]
    skipped, cases = [], []
    for e in conformance.get("estimators", []):
        name = e.get("name", "")
        if e.get("skip") in WHOLE_SKIPS:
            skipped.append((name, e["skip"]))
            continue
        if name not in served:
            skipped.append((name, reasons.get(name) or "not offered in Lean (Generated.lean lists why)"))
            continue
        try:
            construct = kwargs_literal(e.get("construct") or [])
            keywords = kwargs_literal(e.get("fit_keywords") or [])
            r = e.get("refusal")
            refusal = "Option.none"
            if r:
                try:
                    refusal = "Option.some (%s, %s, %s, %s)" % (
                        lean_string(r["param"]), case_value(r["kind"], r.get("value")), lean_string(r.get("stage", "")),
                        lean_string(r.get("text", "")))
                except (Refused, KeyError, TypeError, ValueError):
                    refusal = "Option.none"
            fit_form = e.get("fit_form", "xy")
            cases.append(case_record("Case", [
                lean_string(name), lean_string(e.get("fixture", "shared")), construct, keywords, refusal,
                lean_string(e.get("unknown_keyword", "")), "true" if e.get("labels") else "false",
                "true" if e.get("digest") else "false",
                lean_string(fit_form if isinstance(fit_form, str) else str(fit_form)),
                "true" if e.get("before_fit") else "false", "true" if e.get("gpu_only") else "false"], (5, 10)))
        except (Refused, KeyError, TypeError, ValueError) as why:
            skipped.append((name, "LEFT: a construct value or fit keyword Lean cannot pass: %s" % why))
    out += ["/-- Estimator => why it has no case here. -/",
            "def skipped : Array (String × String) := #[",
            ",\n".join("  (%s, %s)" % (lean_string(n), lean_string(" ".join(str(w).split()))) for n, w in skipped), "]",
            "", "/-- Every estimator the generator wrote: each has a case or a reason (the replay cannot pass by doing "
            "nothing). -/",
            "def offered : Array String := #[%s]" % ", ".join(lean_string(n) for n in sorted(served)), "",
            "def cases : Array Case := #[", ",\n".join(cases), "]", ""]
    # lane adapter-split-key: capi/tests/conformance.json "split_outputs" (split_by_attribute), replayed by
    # lean/Tests/Main.lean through the dynamic call (`Estimator.call`), whose answer the generated method cuts the same
    # way (Runtime.split by the case's attribute): x and y row-major as stated
    splits = []
    for s in conformance.get("split_outputs") or []:
        if s["estimator"] not in served:
            continue
        nested = s.get("nested")
        if nested is not None and nested["estimator"] not in served:
            continue
        splits.append(case_record("SplitCase", [
            lean_string(s["estimator"]), lean_string(s["method"]), "%d" % s["rows"], "%d" % s["cols"],
            "%d" % s["outputs"], "#[%s]" % ", ".join(str(int(k)) for k in s["counts"]), lean_string(s["attribute"]),
            lean_string(nested["param"] if nested is not None else ""),
            lean_string(nested["estimator"] if nested is not None else ""),
            "true" if s.get("whole", True) else "false",
            "#[%s]" % ", ".join(lean_float(v) for v in s["x"]), "#[%s]" % ", ".join(lean_float(v) for v in s["y"])],
            (6, 7, 10, 11)))
    out += ["/-- A split method's case: the per-output cut (split_by_attribute) of `method` after a fit on `outputs` label",
            "columns; `%s` the attribute whose values cut it (Runtime.split, as the generated method). -/"
            % CASE_FIELD["counts_attribute"],
            "structure SplitCase where"] + case_fields("SplitCase") + [
            "  deriving Inhabited", "",
            "def splitCases : Array SplitCase := #[", ",\n".join(splits), "]", "", "end Mojolearn.Tests", ""]
    return "\n".join(out)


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
    plans = _plans_of(plans)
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
    for struct, fields in CASE_STRUCTS.items():
        for core, _ in fields:
            yield "structure:Mojolearn.Tests.%s" % struct, "case_field", core, CASE_FIELD[core]


def render(manifest, conformance, function_conformance=None):
    """The Lean package's generated files (repo-relative path -> text). `function_conformance` is not read: the Lean
    tests call the functions they check by their generated names."""
    plans = plan.build_plans(manifest, conformance, function_conformance)   # the manifest is read once
    estimators, left = lean_offered(plans)
    classes = [e for e in estimators if not e.get("named_ctor")]
    namespaces = module_namespaces(plans, classes)
    functions, fleft = lean_functions(plans, namespaces, classes)
    constants, cleft = constants_text(plans, namespaces, functions, classes)
    eparts = estimator_parts(estimators)
    fparts = function_parts(functions)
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
    files[PKG + "/Tests/ConformanceGenerated.lean"] = conformance_text(conformance, plans)
    return files
