# SPDX-License-Identifier: Apache-2.0
"""THE MOJO TEMPLATE (tools/ops/gen_adapters.py --lang mojo; lane ADAPTER-GEN).

Writes mojo_api/estimators_generated.mojo from capi/mojolearn_api.json: one struct per schema estimator over the
runtime's `Member` (mojo_api/member.mojo, hand-written), made BY NAME (the core's defaults, checks, refusal texts
and stages), with keyword defaults from the manifest, one method per manifest method (fit, predict, transform,
...: the operation and inputs from the manifest) and one typed accessor per fitted attribute (read by name: the
core knows where it is stored).

Mojo's idiom (the only per-language knowledge here): a value type becomes a Mojo type (VALUE_TYPES); a parameter
whose only values are ones a Mojo program cannot hold (an array, None alone) is not offered and takes its default;
data is a row-major `List[Float32]` with its (rows, cols), class codes a `List[Int32]` with their class count. Lane
CORE-ADMIT: a method whose y may be NUMERIC labels (the manifest's input "labels") gets the overloads taking them as
a `List[Float64]` (the core encodes them; `predict_labels` returns them), and the fit method's keyword params are
keyword-only `Optional[...] = None` arguments (None: not given) of every fit form.

Lane A2-R (ABI 9 amended): a method whose y may be labels also takes TEXT labels (`y: List[String]`, fit and score:
Member.fit_text / score_text; the core encodes them) and a predict of class codes gets `<name>_text` (the class index
mapped through classes_); every output is sized by the core (Member.outputs: a query by its schema rule, a fit output
asked of the unfitted state), so no width is guessed and no fit output is left out for its shape; the function
conformance cases are replayed from Mojo (mojo_api/function_conformance_generated.mojo over mojo_api/functions.mojo).

Lane SCHEMA-GEN (spec 3.2 step 5): only the estimators and methods tools/ops/adapter_templates/plan.py offers, less
what Mojo has no form for (`mojo_reason`, `method_left`), each left-out item listed in the generated file's header;
ARRAY / DICT / LIST parameters (the ARRAY note at VALUE_TYPES); QUERY methods through `Member.call` (C24); a required parameter
(C7) has no default.

A RENDERER (lane plans, 2026-12-07): `render` turns the manifest into call plans once (plan.build_plans) and this
module reads only plans: the shared offer (plan.offered_plans), call forms, held / delivered arrays, attribute answers
and tuple-text values are the plan's; what stays here is Mojo's idiom (its types, names and Member's forms:
`mojo_reason`, `named_reason`).
"""
import json
import re
from pathlib import Path

from adapter_templates import names
from adapter_templates import plan

LANG = "mojo"
# repository-relative (gen_adapters.py writes REPO / key): the Mojo adapter tree is under src/ since 2026-12-09
OUT = "src/mojo_api/estimators_generated.mojo"
#: the repository (tools/ops/adapter_templates/ is three levels below it): a case's input file is read from it once, at
#: generation (parity-api)
REPO = Path(__file__).resolve().parents[3]

# manifest value type -> (Mojo type, named-value helper of mojo_api/member.mojo)
VALUE_TYPES = {
    "bool": ("Bool", "named_bool"),
    "int": ("Int", "named_int"),
    "float": ("Float64", "named_float"),
    "str": ("String", "named_text"),
    "int|None": ("Optional[Int]", "named_opt_int"),
    "float|None": ("Optional[Float64]", "named_opt_float"),
    "str|None": ("Optional[String]", "named_opt_text"),
}
NOT_OFFERED = {"None"}                          # only None (the default) is accepted: the core's default holds
MULTI = "Value"                                 # any other union of scalars: mojo_api/member.mojo Value
TUPLE_PREFIX = "Tuple["                         # a fixed-length number tuple ("tuple" with its "length")
# ABI 8 (spec C5 / C6; lane SCHEMA-GEN): an ARRAY parameter (its value type's only non-None part is "array") is
# `Optional[List[Float64]]` row-major with `<name>_cols` (0: a vector), named_array; a DICT parameter ("dict" alone)
# is `<name>_keys: Optional[List[String]]` with `<name>_values`, named_dict (text keys: the option dicts); a LIST
# parameter ("list" alone) is `Optional[List[Float64]]`, named_numbers. In a union with scalars the array / dict /
# list forms are not offered (Value holds scalars): the scalar forms are.
ARRAY, DICT, LIST = "array", "dict", "list"
# the output element types a generated method returns, by the manifest's dtype
ELEMENTS = {"F32": ("Float32", "MEMBER_F32", "0.0"), "I32": ("Int32", "MEMBER_I32", "0"),
            "F64": ("Float64", "MEMBER_F64", "0.0"), "labels": ("Float64", "MEMBER_F64", "0.0")}


def mojo_literal(value, mojo_type):
    if value is None:
        return "None"
    if value is True:
        return "True"
    if value is False:
        return "False"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    return json.dumps(value)


def _param_of(p):
    """A value plan: `p` itself, or the plan of a manifest param (a test hands the helpers a manifest param)."""
    return p if "has_default_number" in p else plan.param_plan(p)


def param_type(p):
    p = _param_of(p)
    if p["value"] in NOT_OFFERED:
        return None, None
    if p["named_value"]:
        # lane forms-b (plan "named_value": MultiLabelBinarizer classes): the value as the caller's list holds it, a
        # `Value` (Value.integers exact, Value.texts, Value.array numbers), read back as given
        return MULTI, None
    if p["value"] in VALUE_TYPES:
        return VALUE_TYPES[p["value"]]
    if p["value"] == "tuple":
        if not p["has_length"]:
            # a tuple of no fixed length (hidden_layer_sizes, an order of any size): a list of numbers
            return LIST, "named_numbers"
        return TUPLE_PREFIX + ", ".join(["Float64"] * p["length"]) + "]", None
    parts = set(p["value"].split("|")) - {"None"}
    if parts == {ARRAY}:
        return ARRAY, "named_array"
    if parts == {DICT}:
        return DICT, "named_dict"
    if parts == {LIST}:
        return LIST, "named_numbers"
    # pass 3 (C_LIBRARY_PASS3_SPEC.md 3.3): a nested estimator or a list of them has no Mojo form in the runtime yet
    # (Member holds no handle value: lane A-MOJO, wave 3); its scalar forms (a scorer's name) are offered
    scalars = parts - {ARRAY, DICT, LIST, "estimator", "estimator_list"}
    if not scalars:
        return None, None   # a union of array / dict / list / estimator forms only: not offered (the default holds)
    if len(scalars) == 1:
        # one scalar type beside array / dict / list forms: that type (KMeans init 'k-means++' as before)
        key = next(iter(scalars)) + ("|None" if "None" in p["value"].split("|") else "")
        if key in VALUE_TYPES:
            return VALUE_TYPES[key]
    return MULTI, None


def literal_fits(p, mojo_type):
    """Can the parameter's default be written as a literal of `mojo_type` (and is it not required)?"""
    p = _param_of(p)
    if p["required"] or p["has_default_number"]:
        return False
    value = p["default"]
    base = mojo_type[len("Optional["):-1] if mojo_type.startswith("Optional[") else mojo_type
    if value is None:
        return mojo_type.startswith("Optional[")
    if base == "Bool":
        return isinstance(value, bool)
    if base == "Int":
        return isinstance(value, int) and not isinstance(value, bool)
    if base == "Float64":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if base == "String":
        return isinstance(value, str)
    return False


#: lane forms-b (ABI 15, PW-4): the family whose construction reads its float32 array values IN PLACE (the C entry's
#: f32_lends: NN_BLOCK, the Mamba / Transformer blocks' and states' pieces); its ARRAY params take a List[Float32] the
#: Member pins (mojo_api/member.mojo `lend_f32`)
LENDS_F32_FAMILIES = ("NN_BLOCK",)


def lends_f32(e):
    """True for an estimator plan of a family that reads lent float32 views in place (LENDS_F32_FAMILIES)."""
    return e.get("family") in LENDS_F32_FAMILIES


def init_text(e):
    """The constructor. Every default is a LITERAL (AGENTS.md part 6: no call as a default argument value; lane
    AUDIT-GEN): a parameter of one Mojo type takes the manifest's default as its literal; a parameter of several
    types (`Value`) or a number tuple is `Optional[...] = None`, where None means NOT GIVEN, so the core's schema
    default applies (`Value.none()` is Python's None)."""
    args = []
    body = ["        var keys = List[String]()", "        var values = List[SchemaValue]()"]
    star = False
    unset = []
    lent_f32 = []  # lane forms-b: the params lent as float32 pins (`lends_f32`)
    if lends_f32(e):
        body.append("        var pins = List[ArcPointer[List[Float32]]]()")
    if e.get("construct_fit") is not None:
        # ABI 11 (sigspec T1, "construct_input": "data"): Python's constructor takes the data and fits
        args += ["data: List[Float32]", "data_rows: Int", "data_cols: Int"]
    held = {h["param"]: h["method"] for h in e["held"]}
    delivered = {d["param"]: d["method"] for d in e["dict_delivered"]}
    after = []
    for p in e["params"]:
        if p.get("reading") == "named_arrays":
            continue   # lane wire-gen (nn3 construct_with): an array block, never a named value (mojo_offered LEFTs it)
        if p["name"] in held:
            # lane adapt2 (nn2b2 W1): the arrays the Member keeps (the caller's float32 buffers, viewed), bound once
            # through the hidden delivering method after the construction
            hm = held[p["name"]]
            arg = mojo_name(p["name"], "param")
            if args and not star:
                args.append("*")
                star = True
            args.append("%s: List[MemberMatrix]" % arg)
            # adapters3 (NOT_IN_CORE row 28): the core's construction steps deliver them (Member.construct_block,
            # core/member_construct_steps.mojo), not a method this template names
            after.append("        self.member.construct_block(%s.copy(), List[String](), True)" % arg)
            continue
        if p["name"] in delivered:
            # lane adapt2 (lm2b GEN 3): the value as an array, or its dict form as named arrays (None at the
            # construction, then the delivering method's named array block)
            dm = delivered[p["name"]]
            arg = mojo_name(p["name"], "param")
            key = json.dumps(p["name"])
            if p["keyword_only"] and not star:
                args.append("*")
                star = True
            args += ["%s: Optional[List[Float64]] = None" % arg, "%s_cols: Int = 0" % arg,
                     "%s_keys: Optional[List[String]] = None" % arg,
                     "%s_arrays: Optional[List[MemberMatrix]] = None" % arg]
            # adapters3 (row 28; leftovers3 W-LO13): the dict form is the DICT naming each array's element count at the
            # construction, its arrays the construction's block, delivered by the core's steps (Member.construct_block)
            body += ["        keys.append(String(%s))" % key,
                     "        if %s:" % arg,
                     "            values.append(named_array(%s.value(), %s_cols))" % (arg, arg),
                     "        elif %s_keys and %s_arrays:" % (arg, arg),
                     "            var counts_ = List[Float64]()",
                     "            for a_ in %s_arrays.value():  # driver-loop: over the named arrays (once)" % arg,
                     "                counts_.append(Float64(a_.rows * (a_.cols if a_.cols > 0 else 1)))",
                     "            values.append(named_dict(%s_keys.value(), counts_))" % arg,
                     "        else:",
                     "            values.append(named_none())"]
            after += ["        if %s_keys and %s_arrays:" % (arg, arg),
                      "            self.member.construct_block(%s_arrays.value().copy(), %s_keys.value(), False)" % (
                          arg, arg)]
            continue
        mojo_type, helper = param_type(p)
        if mojo_type is None:
            continue
        # audit-w2-gen (AGENTS.md part 6: a reserved word as an argument breaks the build): the ARGUMENT is
        # mojo_name(name, "param") (Croston's `alias` -> alias_value); the core's KEY stays the Python name
        key = json.dumps(p["name"])
        p = dict(p, name=mojo_name(p["name"], "param"))
        if p["keyword_only"] and not star:
            args.append("*")
            star = True
        if mojo_type == ARRAY and lends_f32(e):
            # lane forms-b (ABI 15, PW-4: the NN blocks' in-place float32 state): the caller's List[Float32] MOVES into
            # a pin the Member keeps (mojo_api/member.mojo `lend_f32`), the core reads and writes it in place
            lent_f32.append(p["name"])
            if p.get("required"):
                if args and not star:
                    args.append("*")
                    star = True
                args += ["var %s: List[Float32]" % p["name"], "%s_cols: Int" % p["name"]]
                body += ["        keys.append(String(%s))" % key,
                         "        values.append(lend_f32(pins, %s^, %s_cols))" % (p["name"], p["name"])]
                continue
            args += ["var %s: Optional[List[Float32]] = None" % p["name"], "%s_cols: Int = 0" % p["name"]]
            unset.append((p["name"], p["default"], False))
            body += ["        if %s:" % p["name"],
                     "            keys.append(String(%s))" % key,
                     "            values.append(lend_f32(pins, %s.take(), %s_cols))" % (p["name"], p["name"])]
            continue
        if mojo_type in (ARRAY, LIST):
            # required (C7): no default, always given; else Optional, None: not given (the core's default)
            if p.get("required"):
                if args and not star:
                    args.append("*")   # a required argument after defaulted ones: Mojo takes it by name only
                    star = True
                args.append("%s: List[Float64]" % p["name"])
                if mojo_type == ARRAY:
                    args.append("%s_cols: Int" % p["name"])
                body.append("        keys.append(String(%s))" % key)
                body.append("        values.append(%s(%s%s))" % (helper, p["name"],
                                                                 (", %s_cols" % p["name"]) if mojo_type == ARRAY else ""))
                continue
            args.append("%s: Optional[List[Float64]] = None" % p["name"])
            if mojo_type == ARRAY:
                args.append("%s_cols: Int = 0" % p["name"])
            unset.append((p["name"], p["default"], False))
            body.append("        if %s:" % p["name"])
            body.append("            keys.append(String(%s))" % key)
            body.append("            values.append(%s(%s.value()%s))" % (
                helper, p["name"], (", %s_cols" % p["name"]) if mojo_type == ARRAY else ""))
            continue
        if mojo_type == DICT:
            args.append("%s_keys: Optional[List[String]] = None" % p["name"])
            args.append("%s_values: Optional[List[Float64]] = None" % p["name"])
            unset.append((p["name"], p["default"], False))
            body.append("        if %s_keys and %s_values:" % (p["name"], p["name"]))
            body.append("            keys.append(String(%s))" % key)
            body.append("            values.append(named_dict(%s_keys.value(), %s_values.value()))" % (
                p["name"], p["name"]))
            continue
        if mojo_type != MULTI and not mojo_type.startswith(TUPLE_PREFIX) and not literal_fits(p, mojo_type):
            mojo_type = MULTI   # a default the one Mojo type cannot hold (a spelling, a list): not given = default
        if mojo_type == MULTI or mojo_type.startswith(TUPLE_PREFIX):
            args.append("%s: Optional[%s] = None" % (p["name"], mojo_type))
            unset.append((p["name"], p["default"], mojo_type == MULTI))
            body.append("        if %s:" % p["name"])
            body.append("            keys.append(String(%s))" % key)
            if mojo_type == MULTI:
                body.append("            values.append(%s.value().named())" % p["name"])
            else:
                count = int(mojo_type[len(TUPLE_PREFIX):].count("Float64"))
                body.append("            var numbers: List[Float64] = [%s]" % ", ".join(
                    "%s.value()[%d]" % (p["name"], k) for k in range(count)))
                body.append("            values.append(named_numbers(numbers))")
            continue
        args.append("%s: %s = %s" % (p["name"], mojo_type, mojo_literal(p["default"], mojo_type)))
        body.append("        keys.append(String(%s))" % key)
        body.append("        values.append(%s(%s))" % (helper, p["name"]))
    body.append("        self.member = Member(String(%s), keys^, values^)" % json.dumps(e["name"]))
    if lends_f32(e):
        # lane forms-b: the pins live with the Member (and its clones): the state reads the lent float32 views
        body.append("        self.member.pins = pins^")
    body += after
    if e.get("construct_fit") is not None:
        body.append('        self.member.fit(f32_matrix(data, data_rows, data_cols, "X"), MemberMatrix(), MemberMatrix(), 0)')
    doc = "%s (the Python class's parameters, names, order and defaults" % e["doc"].rstrip(".")
    if e.get("construct_fit") is not None:
        doc += "; it takes the data (data_rows x data_cols, row-major) and fits, as the Python constructor does"
    if unset:
        shown = ", ".join("%s=%s" % (name, ("(%s)" % ", ".join(repr(v) for v in default))
                                     if isinstance(default, list) else repr(default))
                          for name, default, _ in unset)
        doc += "; a parameter left None takes the core's default: %s" % shown
        if any(multi for _, _, multi in unset):
            doc += "; `Value.none()` is Python's None"
    return (["    def __init__(out self%s) raises:" % "".join(", " + a for a in args), '        """%s)."""' % doc] + body +
            # ABI 11 (decision (m)): a Member the core made (a loaded file, a clone) as this struct (load / clone)
            ["", "    def __init__(out self, *, var wrapped: Member):",
             '        """This estimator over a state the core made and named %s (`load`, `clone`)."""' % e["name"],
             "        self.member = wrapped^"])


# (adapters4: `keyword_offered`, the plain-scalar test, is deleted: `fit_keyword_form` is the one keyword form of fit,
# admit and named methods)


#: MOJO'S OFFER RULES: the shared ones, but a rank-3 X stays out (adapters4, difference 6: the generated methods take X
#: as a rows x cols List[Float32]; MemberMatrix.steps has no argument here yet, so a sequence X is reached through
#: Member.call with a MemberMatrix of its steps)
MOJO_RULES = dict(plan.OFFER_RULES, x_commas=(1,),
                  x_word="the Mojo methods take a rows x cols list (a rank-3 X: Member.call with MemberMatrix.steps)")


#: an optional scalar type's base and its named-value helper (adapters4, `fit_keyword_form`)
OPTIONAL_BASES = {"Optional[Int]": ("Int", "named_int"), "Optional[Float64]": ("Float64", "named_float"),
                  "Optional[String]": ("String", "named_text")}


def fit_keyword_form(q):
    """adapters4 (genfix4 G4-3: Sequential.fit's devices, logical_shards, checkpoint_every, checkpoint_path, the fit
    keywords every other adapter sends as named fit values): (Mojo type, the value expression with %s the argument) of a
    fit keyword the Mojo method offers as `Optional[T] = None` (not given: the core's default), or None. A plain scalar;
    an optional scalar whose default is None (not given IS Python's None); a union of scalars or a list of numbers as a
    `Value` (Value.integer, .numbers, ...: member.mojo)."""
    mojo_type, helper = param_type(q)
    if mojo_type in ("Bool", "Int", "Float64", "String"):
        return mojo_type, "%s(%%s.value())" % helper
    if mojo_type in OPTIONAL_BASES and q.get("default") is None and not q.get("has_default_number"):
        base, named = OPTIONAL_BASES[mojo_type]
        return base, "%s(%%s.value())" % named
    if mojo_type == MULTI:
        return "Value", "%s.value().named()"
    return None


def array_keyword(q):
    """ABI 11 (decision (m)): a method keyword whose value is an array / list / tuple (alone or with None) travels as
    an ARRAY value: `Optional[List[Float64]] = None` (named_array, a vector)."""
    parts = set(str(q.get("value", "")).split("|")) - {"None"}
    return bool(parts) and parts <= {"array", "list", "tuple"}


def keyword_args(m, fit_params):
    """The fit keywords as arguments (`Optional[T] = None`: not given) and the body lines that turn the given ones
    into named values (`fit_keys`, `fit_values`): the plain-typed ones; ABI 11 the array-valued ones (ARRAY values)
    and the method's KEYWORD_INPUTS (exog an ARRAY of `exog_cols` columns, lengths INTEGERS, classes an ARRAY under
    the key "classes" given as `class_values`). Python's positional keywords (offer.positional_keywords) come first,
    positionally; the rest are keyword-only. Returns (positional args, keyword-only args, body)."""
    first = m["python_positional"]
    pos, args = [], []
    body = ["        var fit_keys = List[String]()", "        var fit_values = List[SchemaValue]()"]
    taken = method_names(m)
    for q in fit_params:
        # the argument is mojo_arg(name) (a reserved word, or a name of THIS method's own arguments and locals,
        # renamed: AGENTS.md part 6, lane adapter-fix); the core's key the Python name
        arg = mojo_arg(q["name"], taken)
        if array_keyword(q):
            text, line = "%s: Optional[List[Float64]] = None" % arg, "named_array(%s.value(), 0)" % arg
        elif fit_keyword_form(q) is not None:
            # (adapters4, genfix4 G4-3: an optional scalar of default None and a union as a Value too)
            mojo_type, expr = fit_keyword_form(q)
            text, line = "%s: Optional[%s] = None" % (arg, mojo_type), expr % arg
        else:
            continue   # listed in the file's header (`keyword_left`): the core's default holds
        (pos if q["name"] in first else args).append(text)
        body.append("        if %s:" % arg)
        body.append("            fit_keys.append(String(%s))" % json.dumps(q["name"]))
        body.append("            fit_values.append(%s)" % line)
    if m.get("fit_keywords_of") and m["op"] == "FIT":
        # lane forms-b round 2 (wiring-core's "fit_keywords_of": RFE.fit(**fit_params)): the nested estimator's fit
        # keywords by name, sent beside the fit's own; the core reads them by that estimator's fit view
        args += ["fit_params_keys: Optional[List[String]] = None",
                 "fit_params_values: Optional[List[SchemaValue]] = None"]
        body += ["        if fit_params_keys and fit_params_values:",
                 "            ref fk_ = fit_params_keys.value()",
                 "            ref fv_ = fit_params_values.value()",
                 "            for k_ in range(min(len(fk_), len(fv_))):  # driver-loop: over the forwarded keywords",
                 "                fit_keys.append(fk_[k_].copy())",
                 "                fit_values.append(fv_[k_].copy())"]
    for i in m["inputs"]:
        if i["name"] not in plan.KEYWORD_INPUTS:
            continue
        key = json.dumps(i["name"])
        if i["name"] == "exog":
            args += ["exog: Optional[List[Float64]] = None", "exog_cols: Int = 0"]
            line, var = "named_array(exog.value(), exog_cols)", "exog"
        elif i["name"] == "lengths":
            args.append("lengths: Optional[List[Int64]] = None")
            line, var = "named_integers(lengths.value(), 0)", "lengths"
        else:
            # Python's classes= (every class of the partial fits, numbers): `classes` is the class-code count here
            args.append("class_values: Optional[List[Float64]] = None")
            line, var = "named_array(class_values.value(), 0)", "class_values"
        body += ["        if %s:" % var, "            fit_keys.append(String(%s))" % key,
                 "            fit_values.append(%s)" % line]
    return pos, args, body


TEXT = "text"   # the third labels form (lane A2-R, ABI 9 amended): y a List[String] of TEXT labels the core encodes


def data_args(m, weighted, labels=False):
    """The method's data arguments and the views they make (X, y, sample_weight, classes, targets). `weighted`:
    the overload that takes sample_weight (no default: a `List[Float32]()` default would be a call as a default
    argument value, AGENTS.md part 6; the overload without it passes no weights). `labels`: False (class codes),
    True (numeric labels, List[Float64]) or TEXT (text labels, List[String]: the runtime packs them once and the core
    encodes them; `y_view` is then the List itself, handed to Member.fit_text / score_text)."""
    names = {i["name"]: i for i in m["inputs"]}
    args = ["x: List[Float32]"]
    y_view = "MemberMatrix()"
    classes = "0"
    tail = []
    if "y" in names:
        y = names["y"]
        # adapters3 (NOT_IN_CORE row 4): y goes AS HELD with MEMBER_CLASSES_GIVEN, routed by the core
        # (Member._route_y: labels encoded, targets cast); only the class-codes overload keeps its count
        if y["class_codes"] and labels == TEXT:
            args.append("y: List[String]")
            y_view = "y"
            classes = "MEMBER_CLASSES_GIVEN"
        elif y["class_codes"] and labels:
            args.append("y: List[Float64]")
            y_view = 'labels_matrix(y, rows, "y")'
            classes = "MEMBER_CLASSES_GIVEN"
        elif y["class_codes"]:
            args.append("y: List[Int32]")
            y_view = 'i32_matrix(y, rows, "y")'
        else:
            args.append("y: List[Float32]")
            y_view = 'f32_matrix(y, rows, targets, "y")' if y["shape"].endswith(",t]") else 'f32_matrix(y, rows, 1, "y")'
            classes = "MEMBER_CLASSES_GIVEN"
            if y["shape"].endswith(",t]"):
                tail.append("targets: Int = 1")
    args += ["rows: Int", "cols: Int"]
    if "y" in names and names["y"]["class_codes"] and not labels:
        args.append("classes: Int")
        classes = "classes"
    w_view = "MemberMatrix()"
    if weighted:
        args.append("sample_weight: List[Float32]")
        w_view = "weights_matrix(sample_weight, rows)"
    return args + tail, y_view, w_view, classes


def targets_word(m):
    """The y columns of a method's coming call for the core's sizing (`Member.outputs`): the `targets` argument of a
    "[n,t]" y, 1 for another y, 0 without one."""
    for i in m["inputs"]:
        if i["name"] == "y":
            return "targets" if i["shape"].endswith(",t]") else "1"
    return "0"


def mojo_reason(m):
    """Why the Mojo adapter does not offer an otherwise offered method (offer.method_reason) through its method forms
    (`method_text`), or None. A fit output of any shape is offered (lane A2-R): the core sizes it, asked of the
    unfitted state (`Member.outputs`, the two-call protocol), and a member that cannot size it before the fit refuses
    in its own words. ABI 11 (lane W2-GEN T-GM): offer.py now offers methods of every call form (offer.call_form), an
    X-less method and the array-valued KEYWORD_INPUTS; what Member has no call for is LEFT here with its reason (the
    RESULT form of a rows method is a named method over `Member.call_result`: named_reason, audit-w2-gen)."""
    form = m["output_form"]
    call = m["call_form"]
    names = [i["name"] for i in m["inputs"]]
    if call == "result":
        # audit-w2-gen: Member.call_result exists (mojo_api/member.mojo, W2-CAPI); a RESULT method it serves is a
        # named method (named_reason / named_method_text); this is the reason of one it does not serve
        return "call form \"result\" (%s): %s" % (", ".join(
            o["name"] for o in m.get("outputs") or []) or "outputs sized by the data or the keywords",
            named_reason(m) or "no Member form for it")
    if "X" not in names:
        return "a method without X: Mojo's method forms take X (List[Float32])"
    x = next(i for i in m["inputs"] if i["name"] == "X")
    if x.get("dtype") not in (None, "F32"):
        # W2: X "given" (datetimes as DATETIME_NS) or "C64": Mojo's X is a row-major List[Float32]
        return "takes X of dtype %s: Mojo's X is List[Float32] (no datetime or complex form in Member)" % x["dtype"]
    keyword_inputs = [n for n in names if n in plan.KEYWORD_INPUTS]
    if keyword_inputs and not (m["op"] == "FIT" and m.get("fit_output") is None) and m["op"] != "PARTIAL_FIT":
        return ("takes %s on a %s: Member's call of it takes no keywords (fit and partial_fit pass them)" % (
            ", ".join(keyword_inputs), m["op"]))
    if m["result_object_given"] and not (m["op"] == "FIT" and m.get("fit_output") is None):
        return "returns Python's %s from a %s: Mojo reads it after a fit only" % (
            m["result_object_class"], m["op"])
    if form == "rows" and m["output_dtype"] not in ELEMENTS:
        return "an output of dtype %s has no Mojo form here" % m["output_dtype"]
    if form == "scalar" and m.get("query") is not None:
        return "a scalar query: no Member call for it"
    return None


def method_left(e, m, fit_params):
    """What of an offered method the Mojo adapter leaves out (header lines): non-fit keyword params (the core's
    defaults hold: Member has no call keywords), fit keywords of a type with no Mojo form, and fit keywords on a
    fit output method (Member.fit_output takes none)."""
    left = []
    if m["op"] not in ("FIT", "PARTIAL_FIT") and m.get("params"):
        left.append((e["name"], m["name"], "its keywords %s are not offered (the core's defaults hold)" % ", ".join(
            q["name"] for q in m["params"])))
    if m["op"] == "FIT" and m["fit_output"] is not None and fit_params:
        left.append((e["name"], m["name"], "the fit keywords are not offered on it (Member.fit_output takes none)"))
    own = fit_params if m["name"] == "fit" else (m.get("params") or [] if m["op"] == "PARTIAL_FIT" else [])
    skipped = [q["name"] for q in own if fit_keyword_form(q) is None and not array_keyword(q)]
    if skipped:
        left.append((e["name"], m["name"], "the keywords %s have no Mojo form here" % ", ".join(skipped)))
    return left


#: lane forms-c (plan `x_table` / `text_x`, TABLE_FORM "mojo"): the list X arguments of a method form and their table
#: form (`table_variant`)
_LIST_X = "x: List[Float32]"
_LIST_SHAPE = ", rows: Int, cols: Int"
_LIST_VIEW = 'f32_matrix(x, rows, cols, "X")'
_WORD = re.compile(r"\b(rows|cols)\b")


def table_variant(block):
    """Lane forms-c: one generated method form (its def line, docstring and body) as its TABLE overload: `mut x: Table`
    in place of `x: List[Float32], rows: Int, cols: Int`, the X view `x.matrix()` (THE TABLE X: Member admits it
    through the core's table admission), the apply / query helpers' table overloads (`x` alone), and `rows` / `cols`
    read from the table where the body still names them (y's and the weights' views, a fit output's sizing)."""
    head = block[0].replace(_LIST_X, "mut x: Table").replace(_LIST_SHAPE, "")
    body = [line.replace(_LIST_VIEW, "x.matrix()").replace("x, rows, cols)", "x)") for line in block[2:]]
    names = {w for line in body for w in _WORD.findall(line)}
    shape = ["        var %s = x.%s()" % (w, w) for w in ("rows", "cols") if w in names]
    return [head, block[1]] + shape + body


def _with_tables(blocks, tables):
    """Each method form of `blocks`, then (`tables`) its table overload (`table_variant`); blank lines between."""
    out = []
    for block in blocks:
        for form in ([block, table_variant(block)] if tables else [block]):
            if out:
                out.append("")
            out += form
    return out


def method_text(m, fit_params, tables=False):
    """One method; a method taking sample_weight is two overloads (with and without it); a method whose y may be
    numeric labels has both again with `y: List[Float64]` (the core encodes them), and a predict of class codes a
    `predict_labels` beside it; a fit form takes the fit method's keywords. Lane forms-c: `tables` (the estimator's
    plan `text_x`: its family reads a table's text and categorical columns) with the method plan's `x_table` gives each
    form a TABLE overload (`table_variant`: X a `Table`); every other estimator's table X goes through `Member` with
    `Table.matrix()` (its columns can only be numbers, which the list form already takes)."""
    return _with_tables(_method_blocks(m, fit_params), bool(tables and m.get("x_table")))


def _method_blocks(m, fit_params):
    """The method's forms as separate blocks (`method_text`)."""
    takes_weights = any(i["name"] == "sample_weight" for i in m["inputs"])
    takes_labels = any(i["name"] == "y" and i.get("labels") for i in m["inputs"])
    # TEXT labels (lane A2-R, ABI 9 amended): a fit (no fit output) and a score take them; a partial fit takes class
    # codes only (capi/mojolearn_core.h THE LABELS RULE) and a fit output of a text fit has no Member form
    text_form = takes_labels and ((m["op"] == "FIT" and m["fit_output"] is None) or m["output_form"] == "scalar")
    blocks = []
    for labels in ([False, True] + ([TEXT] if text_form else []) if takes_labels else [False]):
        for weighted in ([False, True] if takes_weights else [False]):
            if m["op"] == "FIT" and m["fit_output"] is None:
                kw_params = fit_params
            elif m["op"] == "PARTIAL_FIT":
                kw_params = m.get("params") or []   # ABI 10/11: Member.partial_fit takes its keywords
            else:
                kw_params = None
            blocks.append(_method_variant(m, weighted, labels, kw_params))
    if m["output_role"] == "class_codes" and m["op"] == "PREDICT":
        blocks.append(["    def %s_labels(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:" % m["name"],
                       '        """`%s` of a fit on numeric labels: the labels themselves (the core maps the codes '
                       'back)."""' % m["name"],
                       "        return apply_float64(self.member, MEMBER_OP_%s, x, rows, cols)" % m["op"]])
        blocks.append(["    def %s_text(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[String]:" % m["name"],
                       '        """`%s` of a fit on TEXT labels: the core writes each row\'s class index, mapped through '
                       'classes_ (read once after the fit)."""' % m["name"],
                       '        return self.member.predict_text(MEMBER_OP_%s, f32_matrix(x, rows, cols, "X"))' % m["op"]])
    if plan.split_by_attribute(m):
        # lane adapter-split-key (plan.py SPLIT rule): the per-output form, one row-major List per output (a flat List
        # has no column view: one copy of each output's columns), k_j from Member.split_counts; it calls the core
        # itself (the one-array method refuses a fit of several outputs: _method_variant)
        sb = plan.split_by_attribute(m)
        elem = ELEMENTS[m["output_dtype"]][0]
        blocks.append(["    def %s_outputs(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[List[%s]]:"
                       % (m["name"], elem),
                       '        """`%s` per output: %s"""' % (m["name"], plan.split_doc(sb, None, "parts")),
                       "        var whole = apply_%s(self.member, MEMBER_OP_%s, x, rows, cols)" % (elem.lower(), m["op"]),
                       "        var name = String(%s)" % json.dumps(sb),
                       "        return split_columns_%s(whole, rows, self.member.split_counts(name), name)" % elem.lower()])
    return blocks


def mojo_split_offered(m):
    """Lane adapter-split-key: True when a rows method's per-output form `<method>_outputs(x, rows, cols)` is written
    (plan split_by_attribute on a plain X-only rows method answering float32 or float64); the conformance's split cases
    call only such a method."""
    return bool(m.get("split_by_attribute") and m["output_form"] == "rows" and m.get("query") is None
                and m["output_dtype"] in ("F32", "F64") and not m["output_dtype_from_block"]
                and [i["name"] for i in m["inputs"]] == ["X"] and m["op"] not in ("FIT", "PARTIAL_FIT"))


def mojo_forms_doc(m):
    """Lane forms-b round 2 (wiring-core's method keys): what the method also takes, in Mojo's words ("" for none)."""
    extra = ""
    if m.get("x_rank4"):
        # "x_rank4" (MOJOLEARN_INPUT_X4): X is the C form already: n rows of c * h * w values in C order
        extra += " Images (n, c, h, w) go as x of rows n and cols c * h * w, C order."
    if m.get("fit_keywords_of"):
        extra += (" fit_params_keys / fit_params_values: the fit keywords of the estimator given as %s."
                  % m["fit_keywords_of"])
    # (lane runtime-decisions: the "exog_rows" doc line is gone with the key: the core lays exog out)
    return extra


def _method_variant(m, weighted, labels, fit_params):
    args, y_view, w_view, classes = data_args(m, weighted, labels)
    kw_pos, kw_args, kw_body = keyword_args(m, fit_params) if fit_params is not None else ([], [], [])
    if not (kw_pos or kw_args):
        kw_body = []
    args = args + kw_pos
    if kw_args:
        args = args + ["*"] + kw_args
    kw_args = kw_pos + kw_args
    op = "MEMBER_OP_" + m["op"]
    x_view = 'f32_matrix(x, rows, cols, "X")'
    form = m["output_form"]
    elem, elem_dtype, zero = ELEMENTS.get(m["output_dtype"] or "", (None, None, None))
    if m["output_dtype_from_block"] and m["output_dtype"] in ("F32", "F64", "F16") and form == "rows":
        # adapters4 (genfix4 G4-4): the model's own dtype (F32, F64 or F16 by OUTPUTS): read as float64, which holds
        # each exactly (Mojo's API lists have one element type: never a fixed float32)
        elem, elem_dtype, zero = ELEMENTS["F64"]
    doc ='        """`%s`: %s -> %s.%s"""' % (m["name"], ", ".join(
        i["name"] for i in m["inputs"] if weighted or i["name"] != "sample_weight"),
                                             "self" if form == "self" else (m["output_dtype"] + (
                                                 m["output_shape"] or "")), mojo_forms_doc(m))
    if m["op"] == "FIT" and m["fit_output"] is None:
        if labels == TEXT:
            # text labels: packed once and encoded by the core; classes_ read once after the fit (Member.fit_text)
            return (["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc] + kw_body +
                    ["        self.member.fit_text(%s, y, %s, %s, %s)" % (
                        x_view, w_view, "fit_keys" if kw_args else "List[String]()",
                        "fit_values" if kw_args else "List[SchemaValue]()")])
        if kw_args:
            return (["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc] + kw_body +
                    ["        self.member.fit(%s, %s, %s, %s, fit_keys, fit_values)" % (x_view, y_view, w_view, classes)])
        return ["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc,
                "        self.member.fit(%s, %s, %s, %s)" % (x_view, y_view, w_view, classes)]
    if m["op"] == "FIT":
        # a fit output, SIZED BY THE CORE (the two-call protocol): asked of this state before the fit with the fit's
        # output operation (the member answers from its constructor words, or refuses in its words), then allocated
        # ABI 10 (decision (e), lane A3-R): `fit_outputs` sizes it from the constructor settings and THIS input, fitted
        # or not (the C API's MOJOLEARN_SIZE_FIT_OUTPUT): a refit on wider X is never sized by the last fit
        return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], ", ".join(args), elem), doc,
                "        var size = self.member.fit_outputs(MEMBER_OP_%s, rows, cols, %s)" % (
                    m["fit_output"], targets_word(m)),
                # (lane adapters-cost: the core writes every word of the sized dst, the training rows' output: no
                # fill pass per fit)
                "        var out = List[%s](unsafe_uninit_length=size[0] * size[1])" % elem,
                "        self.member.fit_output(%s, %s, %s, %s, MEMBER_OP_%s, out_matrix(out, size[0], size[1], %s))" % (
                    x_view, y_view, w_view, classes, m["fit_output"], elem_dtype),
                "        return out^"]
    if form == "self" and m["op"] == "PARTIAL_FIT" and kw_args:
        # ABI 10/11: a partial fit with its keywords (Python's classes= as class_values, exog, lengths)
        return (["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc] + kw_body +
                ["        self.member.partial_fit(%s, %s, %s, %s, fit_keys, fit_values)" % (
                    x_view, y_view, w_view, classes)])
    if form == "self":
        return ["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc,
                "        self.member.update(%s, %s, %s, %s, %s)" % (op, x_view, y_view, w_view, classes)]
    if form == "scalar":
        if labels == TEXT:
            return ["    def %s(mut self, %s) raises -> Float64:" % (m["name"], ", ".join(args)), doc,
                    "        return self.member.score_text(%s, %s, y, %s)" % (op, x_view, w_view)]
        return ["    def %s(mut self, %s) raises -> Float64:" % (m["name"], ", ".join(args)), doc,
                "        return self.member.score(%s, %s, %s, %s)" % (op, x_view, y_view, w_view)]
    if m.get("query") is not None:
        # a QUERY method (C24): the base operation with the method's query word (Member.call), SIZED BY ITS OWN RULE
        # (the two-call protocol: predict_log_proba as predict_proba; a size the inputs do not give is refused in
        # words, never its base operation's width)
        return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[%s]:" % (m["name"], elem),
                doc,
                "        return query_%s(self.member, %s, %d, x, rows, cols)" % (elem.lower(), op, m["query"])]
    if m["output_dtype"] == "I32":
        return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:" % m["name"], doc,
                "        return apply_int32(self.member, %s, x, rows, cols)" % op]
    if plan.split_by_attribute(m):
        # lane adapter-split-key (plan.py SPLIT rule, one for every adapter; Mojo's return type is one List): a split
        # method keeps its one-array form, which refuses a fit of several outputs naming `<method>_outputs`
        # (Member.split_refuse after the call: one read), and gains `<method>_outputs` (_method_blocks)
        if not mojo_split_offered(m):
            raise ValueError("mojo_template: %s is cut per output (split_by_attribute) but has no Mojo per-output form"
                             % m["name"])
        sb = plan.split_by_attribute(m)
        split = m["name"] + "_outputs"
        return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[%s]:" % (m["name"], elem),
                doc[:-3] + " " + plan.split_doc(sb, split, "whole") + '"""',
                "        var answer = apply_%s(self.member, %s, x, rows, cols)" % (elem.lower(), op),
                "        self.member.split_refuse(String(%s), String(%s))" % (
                    json.dumps(sb), json.dumps(plan.split_refusal(m["estimator_name"], m["name"], split))),
                "        return answer^"]
    return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[%s]:" % (m["name"], elem), doc,
            "        return apply_%s(self.member, %s, x, rows, cols)" % (elem.lower(), op)]


#: names a Mojo field or argument cannot take (AGENTS.md part 6: out, read, match, case; and the language's words)
#: (lane adapter-names: the words are names.py's table, the one list of Mojo's words; the rule is names.ident's)
MOJO_RESERVED = names.RESERVED["mojo"]
#: lane adapter-fix (2026-12-06; Go's train_test_split `arrays` met its wrapper's local): a keyword argument that meets
#: a name the generated method's OWN arguments and locals take (data_args, keyword_args, named_method_text) takes
#: "_value" (mojo_arg). Lane AUDIT-ADAPTERS2: the names are the method's own (method_names / named_method_names), not
#: one set for every method: the one set renamed keywords that met nothing (MarkovSwitching-style fit's `lengths` ->
#: `lengths_value`, a permutation method's `x` -> `x_value`: the keyword the Python method takes no longer worked)


def method_names(m):
    """The names a fit / update method's own arguments and locals take in EVERY variant of it (data_args over the
    weighted and label forms, keyword_args' locals and its KEYWORD_INPUTS arguments): the same keyword name in every
    overload of one method."""
    inputs = {i["name"] for i in m["inputs"]}
    taken = {"x", "rows", "cols", "fit_keys", "fit_values"}
    if "y" in inputs:
        taken |= {"y", "targets", "classes"}
    if "sample_weight" in inputs:
        taken.add("sample_weight")
    if "exog" in inputs:
        taken |= {"exog", "exog_cols"}
    if "lengths" in inputs:
        taken.add("lengths")
    if "classes" in inputs:
        taken.add("class_values")
    return taken


def named_method_names(m):
    """The names a named method's own arguments and locals take (named_method_text): X's three when it takes X, and
    its `keys` / `values` lists."""
    taken = {"keys", "values"}
    if any(i["name"] == "X" for i in m["inputs"]):
        taken |= {"x", "rows", "cols"}
    return taken


def mojo_name(name, kind):
    """THE MOJO NAME of a manifest name (lane adapter-names: names.ident, the one rule of every adapter): as it is; a
    dot or another character no Mojo name holds "_" (`Class.method` -> Class_method); "_value" after a reserved word
    (`match` -> match_value, `out` -> out_value). Every identifier this template writes from a manifest name is this."""
    return names.ident(LANG, name, kind)


def mojo_field(name):
    """A Python name as a Mojo field name: mojo_name of kind field."""
    return mojo_name(name, "field")


def mojo_arg(name, taken):
    """A method keyword's argument name: mojo_name, then "_value" while it is a name the method's own arguments and
    locals take (`taken`: method_names / named_method_names of that method)."""
    name = mojo_name(name, "param")
    while name in MOJO_RESERVED or name in taken:
        name += "_value"
    return name


def method_ident(m):
    """A method's Mojo name: its protocol's (MOJO_PROTOCOL), else mojo_name of its PUBLIC name (MCMC's fit is run)."""
    return MOJO_PROTOCOL.get(m.get("protocol")) or mojo_name(m["public"], "method")


def fn_constant(path, suffix=""):
    """A function's comptime path constant FN_<PATH><suffix>: the path's plain Mojo form (names.plain) in upper case,
    then mojo_name (an upper-case name is never a Mojo word: the form is the one FN_ had)."""
    return mojo_name("FN_" + names.plain(LANG, path).upper() + suffix, "constant")


def core_name_docs(lines, core, emitted):
    """A renamed definition's docs say its core name (names.renamed_doc): appended to the one-line docstring after
    each `def` of `lines` when the Mojo name is not the core's (an escape-free language: every change is a rename)."""
    if names.bare(LANG, emitted) == core:
        return lines
    out = list(lines)
    for i in range(len(out) - 1):
        doc = out[i + 1]
        if out[i].lstrip().startswith("def ") and doc.lstrip().startswith('"""') and doc.endswith('"""') and \
                len(doc.strip()) > 6:
            out[i + 1] = doc[:-3].rstrip() + " " + names.renamed_doc(core) + '"""'
    return out


def _renamed_defs(lines, old, new):
    """`lines` with each `def <old>(` / `def <old>_...(` of a reader made `def <new>...` (an attribute's accessors are
    written by its manifest name, then renamed here: attribute_text)."""
    if old == new:
        return lines
    head = "    def " + old
    return [("    def " + new + line[len(head):]) if line.startswith(head) and line[len(head):len(head) + 1] in "(_"
            else line for line in lines]


def record_fields(fields, attrs):
    """The (field, read expression) of a struct of reads (ABI 11: "result_object", "compose"), or raise ValueError
    for a field Mojo cannot read into List[Float64] / SchemaValue (the caller LEFTs it). fields: [(name, ("attr" |
    "param", source))]."""
    out = []
    for name, (kind, source) in fields:
        if kind == "param":
            out.append((mojo_field(name), "SchemaValue", "self.member.get_param(String(%s))" % json.dumps(source)))
            continue
        a = attrs.get(source)
        dt = (a.get("as") or a.get("dtype")) if a else None
        if a is None or a.get("state") or a.get("none") or a["compose_given"] or a.get("list") or \
                dt in ("text", "TEXT", "C64", "C128", "BF16") or a.get("dtype_from_block"):
            raise ValueError("its field %s (attribute %s) has no float64 read in Member" % (name, source))
        out.append((mojo_field(name), "List[Float64]", "self.member.attribute_as_f64(String(%s))" % json.dumps(source)))
    return out


def record_struct_text(records, cls, read):
    """The Mojo struct of a record class (declared once per class of one field list into `records`, by class name:
    {cls: (field list, lines)}); raises ValueError for one class of two field lists."""
    key = tuple((f, t) for f, t, _ in read)
    have = records.get(cls)
    if have is not None:
        if have[0] != key:
            raise ValueError("its class %s has another field list on another estimator" % cls)
        return
    lines = ["", "", "struct %s(Movable):" % cls,
             '    """Python\'s %s object: each field read once from the fitted state (float64 row-major) or its '
             'parameters (get_param)."""' % cls, ""]
    lines += ["    var %s: %s" % (f, t) for f, t, _ in read]
    lines += ["", "    def __init__(out self%s):" % "".join(", var %s: %s" % (f, t) for f, t, _ in read)]
    lines += ["        self.%s = %s^" % (f, f) for f, _, _ in read] or ["        pass"]
    records[cls] = (key, lines)


def record_reader_text(method, cls, read, doc):
    """The struct's reader on the estimator (`method`), each field read once."""
    return ["    def %s(self) raises -> %s:" % (method, cls), '        """%s"""' % doc,
            "        return %s(%s)" % (cls, ", ".join(expr for _, _, expr in read))]


def snake(name):
    """A class name in snake case (DecomposeResult -> decompose_result)."""
    out = []
    for k, ch in enumerate(name):
        if ch.isupper() and k > 0 and not name[k - 1].isupper():
            out.append("_")
        out.append(ch.lower())
    return "".join(out)


def attribute_lines(a):
    """An attribute's accessors under its Mojo name (mojo_name of kind attribute; lane adapter-names): written by the
    manifest name (attribute_text: the core's key stays it), each `def` renamed, the docs saying the core name."""
    name = mojo_name(a["name"], "attribute")
    return core_name_docs(_renamed_defs(attribute_text(a), a["name"], name), a["name"], name)


def attribute_text(a):
    # ABI 10 (lane A3-R): a handle-valued attribute (decision (d)) is a NEW fitted Member the caller owns (item -1: the
    # attribute itself; a list's item i); a list attribute item by item; a setting-shaped one has its shape beside it
    answer = a["answer"]
    doc = (a.get("doc") or a["name"]).rstrip(".")
    if answer == "class_value":
        # lane adapt2 (nn2b2 W2): the class's constant, no read
        return ["    def %s(self) -> String:" % a["name"], '        """%s: the class\'s constant."""' % doc,
                "        return String(%s)" % json.dumps(str(a["class_value"]))]
    if answer == "param":
        # lane adapt2 (nn2b2 W2): the construction value (the record), no fitted read
        return ["    def %s(self) raises -> SchemaValue:" % a["name"],
                '        """%s: the construction value (get_param)."""' % doc,
                "        return self.member.get_param(String(%s))" % json.dumps(a["name"])]
    if answer == "dict_keys":
        # lane adapt2 (lack-b3 W-DICT): the values of Python's dict, one per key of the manifest's, in order
        keys = ", ".join(json.dumps(k) for k in a["dict_keys"])
        return ["    def %s(self) raises -> List[Float64]:" % a["name"],
                '        """%s: Python\'s dict over the keys %s, its values in that order."""' % (
                    doc, ", ".join(a["dict_keys"])),
                "        var keys: List[String] = [%s]" % keys,
                "        return self.member.attribute_dict(String(%s), keys)" % json.dumps(a["name"])]
    if answer == "none_sentinel":
        # lane adapt2 (lack-b2 W9): an int read whose entries may be None; ABI 14 (lane adapters2): which entries are
        # None is the core's presented form (Member.attribute_optional), no sentinel written here
        return ["    def %s(self) raises -> List[Optional[Int]]:" % a["name"],
                '        """%s: an entry may be None (Python\'s None); an empty list is None."""' % doc,
                "        return self.member.attribute_optional(String(%s))" % json.dumps(a["name"])]
    if a.get("none"):
        # ABI 11 (audit-p3-n-rand N-1): always Python's None: no read
        return ["    def %s(self) -> Optional[List[Float64]]:" % a["name"],
                '        """%s: always Python\'s None."""' % (a.get("doc") or a["name"]).rstrip("."),
                "        return None"]
    cf = a.get("container_form")
    if cf:
        contained = container_attribute_text(a, cf, doc)
        if contained is not None:
            return contained
    if a.get("ragged_lengths"):
        # lane wire-gen2 (lm1 G5): a list of byte strings, item by item (Member.attribute_item_bytes)
        return ["    def %s(self, item: Int) raises -> List[UInt8]:" % a["name"],
                '        """%s: item `item`, its bytes."""' % (a.get("doc") or a["name"]).rstrip("."),
                "        return self.member.attribute_item_bytes(String(%s), item)" % json.dumps(a["name"]),
                "", "    def %s_count(self) raises -> Int:" % a["name"],
                '        """The item count of %s."""' % a["name"],
                "        return self.member.attribute_items(String(%s))" % json.dumps(a["name"])]
    if a.get("text"):
        # lane wire-gen2 (lm1 G2): UTF-8 text / a JSON document as its text (Member.attribute_text)
        return ["    def %s(self) raises -> String:" % a["name"],
                '        """%s (%s)."""' % ((a.get("doc") or a["name"]).rstrip("."),
                                         "its JSON text" if a["text"] == "json" else "UTF-8 text"),
                "        return self.member.attribute_text(String(%s))" % json.dumps(a["name"])]
    if a.get("state"):
        return ["    def %s(self, item: Int) raises -> Member:" % a["name"],
                '        """%s: a new fitted Member (item -1 the attribute itself, else item `item` of the list)."""'
                % a["doc"].rstrip("."),
                "        return self.member.attribute_state(String(%s), item)" % json.dumps(a["name"])]
    if a.get("list"):
        return ["    def %s(self, item: Int) raises -> List[Float64]:" % a["name"],
                '        """%s: item `item`, float64 row-major."""' % a["doc"].rstrip("."),
                "        return self.member.attribute_item_f64(String(%s), item)" % json.dumps(a["name"]),
                "", "    def %s_count(self) raises -> Int:" % a["name"],
                '        """The item count of %s."""' % a["name"],
                "        return self.member.attribute_items(String(%s))" % json.dumps(a["name"])]
    if a.get("shape_by_state"):
        return _attribute_plain(a) + [
            "", "    def %s_shape(self) raises -> List[Int]:" % a["name"],
            '        """[rank, extents...] of %s as this fit\'s settings shape it."""' % a["name"],
            "        return self.member.attribute_shape(String(%s))" % json.dumps(a["name"])]
    if (a.get("rank") or 0) > 3 or a.get("shape_block"):
        # lane forms-b (ABI 15, attribute_shape_n): a rank-4+ attribute (Conv2d weight_) is read flat, row-major; its
        # every extent beside it
        return _attribute_plain(a) + [
            "", "    def %s_shape(self) raises -> List[Int]:" % a["name"],
            '        """[rank, extents...] of %s (every extent, up to rank 8)."""' % a["name"],
            "        return self.member.attribute_shape(String(%s))" % json.dumps(a["name"])]
    return _attribute_plain(a)


#: lane forms-b: a container item's Python type as the Mojo type and the conversion of a float64 read `%s`
MOJO_ITEMS = {"int": ("Int", "Int(%s)"), "float": ("Float64", "%s"), "bool": ("Bool", "%s != 0.0")}


def _static_length(shape, at):
    """Extent `at` of a manifest shape ("[2]", "[r,4]") when it is a number, else None."""
    dims = [d.strip() for d in str(shape or "").strip("[]").split(",")]
    if at < len(dims) and dims[at].isdigit():
        return int(dims[at])
    return None


def container_attribute_text(a, cf, doc):
    """Lane forms-b (plan.container_of): an attribute in Mojo's container, or None (the attribute's own form serves it):
    a tuple of a fixed length with mixed item types a Mojo Tuple (one per row: a List of them), a tuple / list of one
    item type a List of it (Int read exactly as int64, Bool, Float64, String; one per row: a List of Lists), a dict a
    keys accessor `<name>_keys` beside the attribute's own (Python's dict is the pairs of the two in order), a CSR record
    a CSRRecord. Each element converted once to its stated type; nothing computed."""
    name, key = a["name"], json.dumps(a["name"])
    types = list(cf["item_types"])
    if cf["container"] == "rows_tuple":
        return None  # (lane wiring-rows: Python's tuple of row arrays; Mojo keeps the attribute's own shaped read)
    if cf["container"] == "csr":
        shape = ", ".join(json.dumps(s) for s in cf["csr_shape"])
        return ["    def %s(self) raises -> CSRRecord:" % name,
                '        """%s: Python\'s CSR matrix (indptr, indices, data and its shape)."""' % doc,
                "        var shape: List[String] = [%s]" % shape,
                "        return self.member.attribute_csr(String(%s), shape)" % key]
    if cf["container"] == "dict":
        if not cf["keys_from"]:
            return None
        kt = types[0] if types else "float"
        kret, kcall = {"int": ("List[Int]", "attribute_ints"), "str": ("List[String]", "attribute_texts")}.get(
            kt, ("List[Float64]", "attribute_as_f64"))
        own = attribute_text(dict(a, container_form=None))
        return own + ["", "    def %s_keys(self) raises -> %s:" % (name, kret),
                      '        """The keys of Python\'s dict %s: the values of %s, in the order of %s\'s items."""' % (
                          name, cf["keys_from"], name),
                      "        return self.member.%s(String(%s))" % (kcall, json.dumps(cf["keys_from"]))]
    if a.get("list") or a.get("state") or a.get("text"):
        return None  # (a list of arrays, models or a text: the attribute's own accessors are the sequence)
    if a.get("dtype") in ("text", "TEXT"):
        return ["    def %s(self) raises -> List[String]:" % name,
                '        """%s (Python\'s %s of texts)."""' % (doc, cf["container"]),
                "        return self.member.attribute_texts(String(%s))" % key]
    width = _static_length(a.get("shape"), 1 if cf["rows"] else 0)
    mixed = len(set(types)) > 1 and all(t in MOJO_ITEMS for t in types)
    if mixed and width and width >= 2:
        items = [types[k % len(types)] for k in range(width)]
        tup = "Tuple[%s]" % ", ".join(MOJO_ITEMS[t][0] for t in items)
        if not cf["rows"]:
            return ["    def %s(self) raises -> %s:" % (name, tup),
                    '        """%s (Python\'s tuple, its items in their types)."""' % doc,
                    "        var v = self.member.attribute_as_f64(String(%s))" % key,
                    "        if len(v) != %d:" % width,
                    '            raise Error("ValueError: mojolearn Mojo API: %s holds " + String(len(v)) + " values, '
                    'not %d")' % (name, width),
                    "        return (%s)" % ", ".join(MOJO_ITEMS[t][1] % ("v[%d]" % k) for k, t in enumerate(items))]
        return ["    def %s(self) raises -> List[%s]:" % (name, tup),
                '        """%s (Python\'s list of tuples, one per row, their items in their types)."""' % doc,
                "        var v = self.member.attribute_as_f64(String(%s))" % key,
                "        var out = List[%s](capacity=len(v) // %d)" % (tup, width),
                "        for r in range(len(v) // %d):  # driver-loop: over the records (one per row)" % width,
                "            out.append((%s))" % ", ".join(
                    MOJO_ITEMS[t][1] % ("v[%d * r + %d]" % (width, k)) for k, t in enumerate(items)),
                "        return out^"]
    one = types[0] if len(set(types)) == 1 else "float"
    elem, call = {"int": ("Int", "attribute_ints"), "bool": ("Bool", "attribute_bools")}.get(
        one, ("Float64", "attribute_as_f64"))
    if not cf["rows"]:
        return ["    def %s(self) raises -> List[%s]:" % (name, elem),
                '        """%s (Python\'s %s of %s)."""' % (doc, cf["container"], one),
                "        return self.member.%s(String(%s))" % (call, key)]
    return ["    def %s(self) raises -> List[List[%s]]:" % (name, elem),
            '        """%s (Python\'s list of %ss, one per row)."""' % (doc, cf["container"]),
            "        var v = self.member.%s(String(%s))" % (call, key),
            "        var shape = self.member.attribute_shape(String(%s))" % key,
            "        var width = shape[2] if shape[0] >= 2 else 2",
            "        var out = List[List[%s]](capacity=len(v) // width if width > 0 else 0)" % elem,
            "        for r in range(len(v) // width if width > 0 else 0):  # driver-loop: over the records (one per row)",
            "            var row = List[%s](capacity=width)" % elem,
            "            for k in range(width):  # small-loop(one record's items)",
            "                row.append(v[width * r + k])",
            "            out.append(row^)",
            "        return out^"]


def _attribute_plain(a):
    if a["dtype"] == "labels":
        # the classes of a fit on numeric labels, float64 or int64 as stored: read as float64 values
        return ["    def %s(self) raises -> List[Float64]:" % a["name"],
                '        """%s (shape %s, the labels\' dtype; as float64)."""' % (a["doc"].rstrip("."), a["shape"]),
                "        return self.member.attribute_as_f64(String(%s))" % json.dumps(a["name"])]
    # the dtype the core serves it as: the manifest's "as" (I64 / BOOL, spec C26) over its stored "dtype" (lane
    # AUDIT-GEN: the typed accessors reinterpret the served bytes, so int32 / int64 / one-byte values read through
    # attribute_f64 were garbage; those now go through attribute_as_f64, which converts)
    served = a.get("as") or a["dtype"]
    if a["rank"] == 0 and served in ("I64", "I32"):
        ret, call = "Int", "attribute_int"
    elif a["rank"] == 0 and served == "F64":
        ret, call = "Float64", "attribute_float"
    elif a["rank"] == 0:
        return ["    def %s(self) raises -> Float64:" % a["name"],
                '        """%s (a scalar, %s, as float64)."""' % (a["doc"].rstrip("."), served),
                "        return self.member.attribute_as_f64(String(%s))[0]" % json.dumps(a["name"])]
    elif served == "F32":
        ret, call = "List[Float32]", "attribute_f32"
    elif served == "F64":
        ret, call = "List[Float64]", "attribute_f64"
    else:
        ret, call = "List[Float64]", "attribute_as_f64"
    return ["    def %s(self) raises -> %s:" % (a["name"], ret),
            '        """%s (shape %s, %s)."""' % (a["doc"].rstrip("."), a["shape"], served),
            "        return self.member.%s(String(%s))" % (call, json.dumps(a["name"]))]


#: Python's protocol methods (the manifest's "protocol") as the Mojo names (W1C-GEN section 3 (5)): __len__ (an Int),
#: items (the RESULT of __iter__), __getitem__(ind), __call__ (ABI 11: a callable estimator)
MOJO_PROTOCOL = {"len": "__len__", "iter": "items", "getitem": "__getitem__", "call": "__call__",
                 # audit doors-data D: Python's obj[key] = value (WaveletPacket's node edit) as a named method with its
                 # keywords (Mojo's __setitem__ would take them positionally, not as the plain keywords this form takes)
                 "setitem": "set_item"}


def names_input(m, q):
    """A NAMES method's text-list keyword (get_feature_names_out's input_features: TEXTS, decision (a)): offered as
    `Optional[List[String]] = None` (named_texts)."""
    parts = set(str(q.get("value", "")).split("|")) - {"None"}
    return m["call_form"] == "names" and bool(parts) and parts <= {"list", "array", "tuple"}


def named_reason(m):
    """ABI 10 (lane A3-R): why a method offer.py leaves out is not served through `Member.call_named` either, or None.
    Served: a method whose outputs are a RESULT (get_feature_names_out's names, a splitter's split / get_n_splits, a
    tree's leaf counts) or one number (a method without X: get_depth, __len__), taking X (or no X) and keywords of a
    plain type. Its outputs come back as `NamedOutputs` (fields by name) or the number."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    form = m["output_form"]
    # audit-w2-gen: a ROWS method of call form "result" (several outputs, X-less or keyword-sized rows: kneighbors,
    # sample, a forecaster's predict(h)) is served by Member.call_result (every output in the RESULT, sized by the core)
    rows_result = form == "rows" and m["call_form"] == "result"
    if form not in ("result", "scalar") and not rows_result:
        return "outputs of form %s through call_named: no Mojo form here yet" % form
    names = [i["name"] for i in m["inputs"]]
    other = [n for n in names if n != "X"]
    if other:
        return "takes %s: the Mojo call_named wrapper passes X only" % ", ".join(other)
    if m["op"] in ("FIT", "PARTIAL_FIT"):
        return "a fit through call_named (Member.fit_result): no generated wrapper yet"
    x = next((i for i in m["inputs"] if i["name"] == "X"), None)
    if x is not None and x["shape"] and x["shape"].count(",") != 1:
        return "takes X of shape %s" % x["shape"]
    if x is not None and x.get("dtype") not in (None, "F32"):
        return "takes X of dtype %s: Mojo's X is List[Float32]" % x["dtype"]
    return None   # (keywords of no plain Mojo type are left to the core's default: a header line, mojo_offered)


def op_word(m):
    """The operation word of a method in Mojo: MEMBER_OP_<op>, or the schema's SCHEMA_OP_NAMES (64) for the names op
    (get_feature_names_out: answered by the core, no member operation)."""
    return "SCHEMA_OP_NAMES" if m["op"] == "NAMES" else "MEMBER_OP_" + m["op"]


def named_method_text(m):
    """A method served through `Member.call_named` (`named_reason`): X when it takes one, its plain keywords
    (`Optional[T] = None`: not given), the query word; a RESULT method answers `NamedOutputs`, a scalar one Float64
    (`__len__`: Int). __getitem__ takes its index positionally (Python's protocol)."""
    name = method_ident(m)
    takes_x = any(i["name"] == "X" for i in m["inputs"])
    args = ["x: List[Float32]", "rows: Int", "cols: Int"] if takes_x else []
    body = ["        var keys = List[String]()", "        var values = List[SchemaValue]()"]
    taken = named_method_names(m)
    if m.get("protocol") == "getitem":
        first = m["params"][0]["name"] if m.get("params") else "ind"
        args.append("%s: Int" % mojo_arg(first, taken))
        body += ["        keys.append(String(%s))" % json.dumps(first),
                 "        values.append(named_int(%s))" % mojo_arg(first, taken)]
    else:
        kw = []
        for q in m.get("params", []):
            # a reserved word or a name of THIS method's arguments and locals renamed (mojo_arg); the key stays Python's
            arg = mojo_arg(q["name"], taken)
            if names_input(m, q):
                # ABI 11 (decision (a)): get_feature_names_out's input_features, a list of texts (TEXTS)
                kw.append("%s: Optional[List[String]] = None" % arg)
                body += ["        if %s:" % arg, "            keys.append(String(%s))" % json.dumps(q["name"]),
                         "            values.append(named_texts(%s.value()))" % arg]
                continue
            form = fit_keyword_form(q)   # (adapters4: the one keyword form of fit, admit and named methods)
            if form is None:
                continue   # the core's default holds (a header line: mojo_offered)
            mojo_type, expr = form
            kw.append("%s: Optional[%s] = None" % (arg, mojo_type))
            body += ["        if %s:" % arg, "            keys.append(String(%s))" % json.dumps(q["name"]),
                     "            values.append(%s)" % (expr % arg)]
        if kw:
            args += ["*"] + kw
    x_view = 'f32_matrix(x, rows, cols, "X")' if takes_x else "MemberMatrix()"
    call = ("self.member.call_named(%s, %d, %s, MemberMatrix(), MemberMatrix(), keys, values, MemberMatrix(), "
            "MemberMatrix())" % (op_word(m), m["query"] if m.get("query") is not None else -1, x_view))
    if m["call_form"] == "names":
        # ABI 11 (decision (a)): op NAMES, the RESULT's one TEXT field "names" as the language's string list
        return ["    def %s(mut self%s) raises -> List[String]:" % (name, "".join(", " + a for a in args)),
                '        """`%s` (the Python method %s): the output feature names (the RESULT\'s TEXT field '
                '"names")."""' % (name, m["name"])] + body + ["        return %s.texts(String(\"names\"))" % call]
    outs = m.get("outputs") or []
    cf = outs[0].get("container_form") if len(outs) == 1 else None
    if cf and not cf["split_by"] and not cf["rows"] and m["output_form"] in ("result", "rows"):
        # lane forms-b (plan.container_of): the one output as Mojo's List (Session.shape: Python's tuple of ints, read
        # exactly as int64; learning_rates: a list of floats)
        if m["output_form"] == "rows":
            call = "self.member.call_result(%s, %d, %s, MemberMatrix(), MemberMatrix(), keys, values)" % (
                op_word(m), m["query"] if m.get("query") is not None else -1, x_view)
        ints = bool(cf["item_types"]) and set(cf["item_types"]) == {"int"}
        return ["    def %s(mut self%s) raises -> List[%s]:" % (name, "".join(", " + a for a in args),
                                                             "Int" if ints else "Float64"),
                '        """`%s` (the Python method %s): Python\'s %s %s."""' % (
                    name, m["name"], cf["container"], outs[0]["name"])] + body + [
            "        return %s.%s(String(%s))" % (call, "ints" if ints else "f64", json.dumps(outs[0]["name"]))]
    nested = (" Python's result[a][b] is the field a__b." if m.get("nested_result") else "")
    doc = '        """`%s` (the Python method %s) through the core\'s call_named: %s.%s"""' % (
        name, m["name"], "its RESULT's fields by name" if m["output_form"] == "result" else "its number", nested)
    if m["output_form"] == "rows":
        # audit-w2-gen (named_reason): every output of the rows method kept in the RESULT, sized by the core
        # (Member.call_result, the C API's call_named with n_dst 0): its fields by name, in Python's tuple order
        call = "self.member.call_result(%s, %d, %s, MemberMatrix(), MemberMatrix(), keys, values)" % (
            op_word(m), m["query"] if m.get("query") is not None else -1, x_view)
        what = ", ".join(o["name"] for o in m.get("outputs") or []) or m["name"]
        doc = '        """`%s` (the Python method %s): its outputs (%s) by name, kept in the core\'s RESULT."""' % (
            name, m["name"], what)
        return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, "".join(", " + a for a in args)), doc] + body + [
            "        return %s" % call]
    if m["output_form"] == "result":
        return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, "".join(", " + a for a in args)), doc] + body + [
            "        return %s" % call]
    ret = "Int" if m.get("protocol") == "len" else "Float64"
    return ["    def %s(mut self%s) raises -> %s:" % (name, "".join(", " + a for a in args), ret), doc] + body + [
        "        return %s(%s.value)" % (ret, call)]


def admit_reason(m):
    """Lane wire-gen (C59): why Member.call_admit does not serve an admit method, or None."""
    # (lane adapt2: several "state" outputs, or one beside other outputs, are Member.call_admit_states' (the new states'
    # handles beside the NamedOutputs, each adopted with Member.adopt_made); nothing is left out for its kinds)
    _ = m
    return None


def admit_method_text(m):
    """Lane wire-gen (C59; Member.call_admit): an admit method. Its declared arrays as MemberMatrix views (a variadic
    list a List[MemberMatrix]; MemberMatrix() an absent optional one), its keywords Optional (None: not given; the
    core checks them in Python's order and words, a required one refused when absent), a tensor id an Int and a list
    of them a List[Int64]. Returns the call's NamedOutputs (RESULT fields by name; `.value` a scalar) and, for a method
    with word outputs (tensor ids, ints), those words beside it."""
    name = method_ident(m)
    if m["hidden"]:
        name = "_" + name  # lane adapt2 (nn2b2 W2): the core's construction step (Member.construct_block), private by name
    taken = {"keys", "values", "arrays_", "words_", "flags_", "result_", "states_"}
    args, body = [], ["        var keys = List[String]()", "        var values = List[SchemaValue]()",
                      "        var arrays_ = List[MemberMatrix]()"]
    # adapters5 (core-asks CA-3; genfix4 G4-2 "held_by"): an estimator param whose held arrays the block passes
    # (GradScaler.step's optimizer) is the caller's Member, first in Python's order: its held arrays go in the declared
    # place and it travels as its ESTIMATOR value (Member.estimator_value: registered once, unregistered at its free)
    owners = {}
    for a in m.get("arrays") or []:
        if a.get("held_by") and a["held_by"] not in owners:
            owners[a["held_by"]] = mojo_arg(a["held_by"], taken)
            taken.add(owners[a["held_by"]])
            args.append("mut %s: Member" % owners[a["held_by"]])
    for a in m.get("arrays") or []:
        if a["held"] and not m.get("arrays_named"):
            # lane adapt2 (nn2b2 W1): the construction's held arrays (Member.held), in the declared place
            body += ["        for k_ in range(len(self.member.held)):  # driver-loop: over the held arrays",
                     "            arrays_.append(self.member.held[k_])"]
            continue
        if a.get("held_by"):
            # adapters5 (CA-3): the owner's held arrays (its own views, the core writes them in place), not the caller's
            owner = owners[a["held_by"]]
            body += ["        for k_ in range(len(%s.held)):  # driver-loop: over the owner's held arrays" % owner,
                     "            arrays_.append(%s.held[k_])" % owner]
            continue
        arg = mojo_arg(a["name"], taken)
        taken.add(arg)
        if a.get("variadic"):
            args.append("%s: List[MemberMatrix]" % arg)
            body += ["        for k_ in range(len(%s)):  # driver-loop: over the caller's arrays" % arg,
                     "            arrays_.append(%s[k_])" % arg]
        else:
            args.append("%s: MemberMatrix" % arg)
            body.append("        arrays_.append(%s)" % arg)
    kw = []
    for q in m.get("params", []):
        key = json.dumps(q["name"])
        if q["name"] in owners:
            # adapters5 (CA-3): the owner as its ESTIMATOR value (its argument named above)
            body += ["        keys.append(String(%s))" % key,
                     "        values.append(%s.estimator_value())" % owners[q["name"]]]
            continue
        arg = mojo_arg(q["name"], taken)
        taken.add(arg)
        if q.get("reading") == "tensor":
            ty, helper = ("List[Int64]", "named_tensors") if q.get("list") else ("Int", "named_int")
        elif q.get("bytes"):
            # lane wire-gen2 (lm1, A3.3): byte strings that may hold NUL (MOJOLEARN_VALUE_BYTES)
            ty, helper = "List[List[UInt8]]", "named_bytes"
        elif q["tuple_texts"]:
            # lane adapt2 (nn1b W4): a list of tuples, each its fields' texts (named_tuple_texts)
            ty, helper = "List[List[String]]", "named_tuple_texts"
        else:
            # (adapters4, genfix4 G4-3 / driver-gaps W-DG1: an admit method's values in the fit keywords' one form,
            # `fit_keyword_form`: a plain scalar, an optional scalar of default None, a union of scalars or numbers as a
            # Value; train_step(s)' devices / logical_shards with them. Before, an optional or union value was dropped)
            form = fit_keyword_form(q)
            if form is None:
                continue   # the core's default holds (a header line: mojo_offered)
            ty, expr = form
            kw.append("%s: Optional[%s] = None" % (arg, ty))
            body += ["        if %s:" % arg, "            keys.append(String(%s))" % key,
                     "            values.append(%s)" % (expr % arg)]
            continue
        kw.append("%s: Optional[%s] = None" % (arg, ty))
        body += ["        if %s:" % arg, "            keys.append(String(%s))" % key,
                 "            values.append(%s(%s.value()))" % (helper, arg)]
    if kw:
        args += ["*"] + kw
    kinds = [o.get("kind") for o in m.get("outputs") or []]
    query = m["query"] if m.get("query") is not None else -1
    lone_class = (m.get("outputs") or [{}])[0].get("kind_name") if kinds == ["state"] else None
    if "state" in kinds and (kinds != ["state"] or not lone_class):
        # lane adapt2 (nn1b W1 several states; a state beside other outputs; lm3c (2) another family's): the call's
        # NamedOutputs, the words into words_, and states_[2k] / [2k + 1] the k-th new state's member handle / kind,
        # each adopted with self.member.adopt_made(states_[2k], <its class>)
        # (a state of one of several classes, "kinds" with no "kind_name": adopt_made_kind with its family's number
        # and the kind the call answers, states_[2j + 1])
        classes = [o.get("kind_name") or "one of %s (adopt_made_kind)" % "/".join(o.get("kinds") or ["?"])
                   for o in m.get("outputs") or [] if o.get("kind") == "state"]
        body.append("        var flags_ = List[Bool]()")
        for k in kinds:
            body.append("        flags_.append(%s)" % ("True" if k in ("tensor", "int") else "False"))
        body.append("        return self.member.call_admit_states(%s, %d, keys, values, arrays_, flags_, words_, "
                    "states_)" % (op_word(m), query))
        doc = ('        """`%s` (the Python method %s): a typed core admission. Outputs: %s; output k\'s word (a tensor '
               'id, an int) is words_[k]; the new states (%s) are states_[2j] (member handles, 0 when not made), each '
               'adopted with self.member.adopt_made(states_[2j], class)."""' % (
                   name, m["name"], ", ".join("%s (%s)" % (o.get("name"), o.get("kind"))
                                              for o in m.get("outputs") or []), ", ".join(classes)))
        sig = "".join(", " + a for a in ["mut words_: List[Int64]", "mut states_: List[Int]"] + args)
        return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, sig), doc] + body
    if kinds == ["state"]:
        # lane wire-gen2 (C55 "state"; Member.call_admit_state): the new state, adopted as a Member of its class
        cls = (m.get("outputs") or [{}])[0].get("kind_name") or ""
        body.append("        return self.member.call_admit_state(%s, %d, keys, values, arrays_, String(%s))"
                    % (op_word(m), query, json.dumps(cls)))
        doc = ('        """`%s` (the Python method %s): a typed core admission answering a NEW %s as a Member this '
               'caller owns (`%s(wrapped=...)` makes the struct of it; keep this object alive while it is '
               'used)."""' % (name, m["name"], cls, cls))
        sig = "".join(", " + a for a in args)
        return ["    def %s(mut self%s) raises -> Member:" % (name, sig), doc] + body
    named_block = bool(m.get("arrays_named"))
    if named_block:
        # lane wire-gen2 (C54 "named": true): the caller names the arrays (a state_dict's names)
        args = ["array_keys_: List[String]"] + args
    body.append("        var flags_ = List[Bool]()")
    for k in kinds:
        body.append("        flags_.append(%s)" % ("True" if k in ("tensor", "int") else "False"))
    has_words = any(k in ("tensor", "int") for k in kinds)
    if not has_words:
        body.append("        var words_ = List[Int64]()")
    if named_block:
        body.append("        return self.member.call_admit_named(%s, %d, keys, values, arrays_, array_keys_, flags_, "
                    "words_)" % (op_word(m), query))
    else:
        body.append("        return self.member.call_admit(%s, %d, keys, values, arrays_, flags_, words_)" % (
            op_word(m), query))
    doc = '        """`%s` (the Python method %s): a typed core admission. Outputs: %s%s."""' % (
        name, m["name"], ", ".join("%s (%s)" % (o.get("name"), o.get("kind")) for o in m.get("outputs") or [])
        or "none", "; output k's word (a tensor id, an int) is words_[k]" if has_words else "")
    if has_words:
        # the word outputs into the caller's list (Mojo: one NamedOutputs return, the words beside it)
        args = ["mut words_: List[Int64]"] + args
    sig = "".join(", " + a for a in args)
    return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, sig), doc] + body


def mojo_offered(plans):
    """The shared offer (plan.offered_plans), less the methods Mojo has no form for (mojo_reason), plus the parts of
    offered methods and the attributes it leaves out: (estimators, left). ABI 10 (lane A3-R): a method the shared offer
    leaves out that `Member.call_named` serves (`named_reason`: RESULT outputs, one number, no X, keywords) is offered as
    a `named_methods` entry; list, setting-shaped and handle-valued attributes have their accessors."""
    estimators, left = plan.offered_plans(plans["estimators"], MOJO_RULES)
    offered_names = {e["name"] for e in estimators}
    still_left = []
    for est, method, reason in left:
        e = next((x for x in estimators if x["name"] == est), None) if method and est in offered_names else None
        m = next((x for x in e["methods"] if x["name"] == method), None) if e is not None else None
        if m is not None and m["call_form"] == "admit":
            still_left.append((est, method, reason))   # lane wire-gen: offer.py's reason for an admit method stands
        elif m is not None and named_reason(m) is None:
            e.setdefault("named_methods", []).append(m)
            skipped = [q["name"] for q in m.get("params", []) if fit_keyword_form(q) is None and not names_input(m, q)]
            if skipped and m.get("protocol") != "getitem":
                still_left.append((est, method, "its keywords %s have no Mojo form here (the core's defaults hold)"
                                   % ", ".join(skipped)))
        else:
            still_left.append((est, method, reason if m is None else named_reason(m)))
    left = still_left
    for e in estimators:
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        keep = []
        for m in e["offered_methods"]:
            if m["call_form"] == "admit":
                # lane wire-gen (C59): Member.call_admit (admit_method_text)
                why = admit_reason(m)
                if why:
                    left.append((e["name"], m["name"], why))
                else:
                    e.setdefault("admit_methods", []).append(m)
                continue
            if e.get("construct_input") == "data" and m["name"] == "fit":
                # ABI 11 (sigspec T1): the constructor takes the data and fits (init_text); no fit method
                why = mojo_reason(m)
                if why:
                    left.append((e["name"], m["name"], "the constructor's fit: %s" % why))
                else:
                    e["construct_fit"] = m
                continue
            named = named_reason(m) is None and (m["call_form"] in ("names", "result") and
                                                 m["output_form"] in ("result", "scalar", "rows") or
                                                 not any(i["name"] == "X" for i in m["inputs"]))
            if named:
                # served by Member.call_named (a RESULT of form "result", get_feature_names_out, an X-less number)
                e.setdefault("named_methods", []).append(m)
                skipped = [q["name"] for q in m.get("params", []) if fit_keyword_form(q) is None
                           and not names_input(m, q)]
                if skipped and m.get("protocol") != "getitem":
                    left.append((e["name"], m["name"], "its keywords %s have no Mojo form here (the core's defaults "
                                 "hold)" % ", ".join(skipped)))
                continue
            why = mojo_reason(m)
            if why:
                left.append((e["name"], m["name"], why))
                continue
            left += method_left(e, m, fit_params)
            keep.append(m)
        e["offered_methods"] = keep
        e.setdefault("named_methods", [])
        if e.get("construct_with"):
            # lane wire-gen2 (nn3 construct_with): the static `with_arrays` makes the state by name and hands the
            # arrays to that method (construct_with_text); LEFT only when the method has no admit form here
            target = next((x for x in e.get("methods") or [] if x.get("name") == e["construct_with"]), None)
            if target is None or target.get("call") != "admit":
                left.append((e["name"], None, "its construction hands a dict of arrays to %s (construct_with), which "
                             "has no admit form here: make the state by name, then call that method" %
                             e["construct_with"]))
            else:
                e["construct_with_method"] = target
        if e.get("kwargs"):
            left.append((e["name"], None, "the aliases its Python **kwargs take: Mojo offers the named parameters "
                         "only"))
        attrs = []
        for a in e["attributes"]:
            dt = a.get("as") or a.get("dtype")
            if a["answer"] is not None:
                attrs.append(a)  # lane adapt2: answered without a plain read (attribute_text)
                continue
            if a.get("c_pending"):
                left.append((e["name"], a["name"], "C path: %s" % a["c_pending"]))
            elif a.get("result"):
                # lane GENFIX3: a meta-estimator's RESULT attribute (mojolearn_estimator_result, its fields by name)
                left.append((e["name"], a["name"], "a RESULT attribute (mojolearn_estimator_result): no Member "
                             "reader of its fields here yet"))
            elif a.get("self"):
                left.append((e["name"], a["name"], "the estimator itself (misc-b W5): the struct is that object"))
            elif ((a.get("ragged_lengths") or a.get("text")) and a.get("dtype") == "U8") or (
                    dt in ("text", "TEXT") and a.get("shape") == "scalar" and not a.get("dtype_from_block")):
                # lm1 G2 / G5 (lane wire-gen2): Member.attribute_text / attribute_item_bytes (attribute_text); a
                # scalar text attribute (a mode word, a JSON spec) as its String
                attrs.append(dict(a, text=a.get("text") or "utf8"))
            elif a.get("none") or a["compose_given"] or a.get("state"):
                attrs.append(a)   # None (no read), a struct of reads, a new Member (attribute_text)
            elif dt in ("text", "TEXT") or a.get("dtype_from_block"):
                left.append((e["name"], a["name"], "a text attribute (or one whose dtype the read decides): no "
                             "Member accessor for it"))
            elif dt in ("C64", "C128", "BF16", "U32", "I8"):
                left.append((e["name"], a["name"], "an attribute of dtype %s: Member reads numbers as float64 only "
                             "(SHARED NEED W2-CAPI: a typed attribute read)" % dt))
            else:
                # ABI 10 (lane A3-R): a "state" attribute is a new Member (Member.attribute_state), a "list" one is
                # read item by item (Member.attribute_items / attribute_item_f64), a "shape_by_state" one has its
                # run-time shape beside its flat words (Member.attribute_shape): attribute_text
                attrs.append(a)
        e["offered_attributes"] = attrs
    return estimators, left


def op_names(estimators):
    """The MEMBER_OP_* names the generated structs use (imported by name; FIT always)."""
    ops = {"FIT"}
    for e in estimators:
        for m in e["offered_methods"] + e.get("named_methods", []) + e.get("admit_methods", []):
            if m["op"] != "NAMES":   # the names op is the schema's SCHEMA_OP_NAMES (`op_word`)
                ops.add(m["op"])
            if m.get("fit_output"):
                ops.add(m["fit_output"])
    return sorted(ops)


def construct_left(estimators, conformance):
    """The offered estimators whose conformance construct values (capi/tests/conformance.json "construct", spec C29;
    lane cfix-shared) the generated constructor has no argument for: the generic case cannot be made from Mojo
    (header lines)."""
    left = []
    by_name = {e["name"]: e for e in estimators}
    for entry in (conformance or {}).get("estimators", []):
        e = by_name.get(entry["name"])
        if e is None:
            continue
        params = {p["name"]: p for p in e["params"]}
        missing = [c["param"] for c in entry.get("construct", []) if c["param"] not in params
                   or param_type(params[c["param"]])[0] is None]
        if missing:
            left.append((e["name"], None, "its conformance construct values %s have no Mojo argument here" % ", ".join(
                missing)))
    return left


FUNCTIONS_OUT = "src/mojo_api/functions_generated.mojo"


def mojo_constant(c):
    """(Mojo comptime type, literal) of a manifest constant a comptime can hold (an int, a float, a bool, a text),
    else None (a table: tuples and dicts have no comptime form here)."""
    v = c["value"]
    if isinstance(v, bool):
        return "Bool", "True" if v else "False"
    if isinstance(v, int):
        return "Int", str(v)
    if isinstance(v, float):
        return "Float64", repr(v)
    if isinstance(v, str):
        return "StaticString", json.dumps(v)
    return None


def constant_name(c):
    """A constant's comptime name <MODULE>_<NAME>: its dotted public name's plain Mojo form (names.plain: the dots and
    any other non-identifier character "_") in upper case, then mojo_name (lane adapter-names)."""
    full = "%s.%s" % (c["module"], c["name"]) if c["module"] else c["name"]
    return mojo_name(names.plain(LANG, full).upper(), "constant")


def constant_renamed(c):
    """True when a constant's comptime name is more than the upper case of its dotted name with "_" for the dots (its
    docs then give the core name)."""
    full = "%s.%s" % (c["module"], c["name"]) if c["module"] else c["name"]
    return constant_name(c) != full.replace(".", "_").upper()


def function_forms_lines(f):
    """Lane forms-b: a function's container outputs and record parts in Mojo's words. An output Python cuts into a list
    of arrays by its lengths output: comptime FN_<PATH>_<OUTPUT>_SPLIT_BY / _SPLIT_MINUS for FunctionOutputs.split; an
    output of Python's ints: read with FunctionOutputs.ints; a whole argument Python also takes as a record: its C-only
    parts by name (each an array key of the call)."""
    lines = []
    base = fn_constant(f["path"])[len("FN_"):]   # (lane adapter-names: the path's plain form, fn_constant)
    for o in f.get("outputs") or []:
        cf = o.get("container_form")
        if not cf:
            continue
        upper = names.plain(LANG, o["name"]).upper()  # (lane adapter-names: an identifier part)
        if cf["split_by"]:
            lines += ["#: %s's %s is Python's list of arrays: FunctionOutputs.split(%s, FN_%s_%s_SPLIT_BY, "
                      "FN_%s_%s_SPLIT_MINUS, FN_%s_%s_SPLIT_ENDS)." % (
                          f["path"], o["name"], json.dumps(o["name"]), base, upper, base, upper, base, upper),
                      "comptime FN_%s_%s_SPLIT_BY = %s" % (base, upper, json.dumps(cf["split_by"])),
                      "comptime FN_%s_%s_SPLIT_MINUS = %d" % (base, upper, int(o.get("split_minus") or 0)),
                      # (round 2, wiring-core's "split_ends": 0 lengths, 1 each item's end, 2 CSR offsets)
                      "comptime FN_%s_%s_SPLIT_ENDS = %d" % (base, upper,
                                                             {True: 1, "offsets": 2}.get(o.get("split_ends"), 0))]
        elif cf["item_types"] and set(cf["item_types"]) == {"int"}:
            lines.append("#: %s's %s is Python's %s of ints: FunctionOutputs.ints(%s)." % (
                f["path"], o["name"], cf["container"], json.dumps(o["name"])))
    lines += function_state_lines(f, base)
    wholes = {}
    for a in f.get("arrays") or []:
        if a.get("part_of"):
            wholes.setdefault(a["part_of"], []).append(a["name"])
    for whole, parts in wholes.items():
        lines.append("#: %s's %s may be given as its record's parts, each an array by its name: %s." % (
            f["path"], whole, ", ".join(parts)))
    return lines


def function_state_lines(f, base):
    """Lane forms-b round 2 (wiring-core's function output keys) in Mojo's words: a scalar flag (plan "bool_outputs")
    read with FunctionOutputs.flag; an output of NEW state handles with its families output ("state_family") taken item
    by item (FunctionOutputs.take_state, FN_<PATH>_<OUTPUT>_STATE_FAMILY); a scalar state handle ("handle_family")
    taken with its family (FunctionOutputs.take_handle, FN_<PATH>_<OUTPUT>_HANDLE_FAMILY) unless it is the handle of the
    estimator given as FN_<PATH>_<OUTPUT>_GIVEN_PARAM (FunctionOutputs.handle compares)."""
    lines = []
    for name in f.get("bool_outputs") or []:
        lines.append("#: %s's %s is Python's bool: FunctionOutputs.flag(%s)." % (f["path"], name, json.dumps(name)))
    for o in f.get("outputs") or []:
        upper = names.plain(LANG, o["name"]).upper()  # (lane adapter-names: an identifier part)
        if o.get("state_family"):
            lines += ["#: %s's %s holds new states (Python's fitted estimators): FunctionOutputs.take_state(%s, "
                      "FN_%s_%s_STATE_FAMILY, item)." % (f["path"], o["name"], json.dumps(o["name"]), base, upper),
                      "comptime FN_%s_%s_STATE_FAMILY = %s" % (base, upper, json.dumps(o["state_family"]))]
        if "handle_family" in o:
            lines += ["#: %s's %s is a state handle: FunctionOutputs.take_handle(%s, FN_%s_%s_HANDLE_FAMILY), unless "
                      "FunctionOutputs.handle(%s) is the estimator you gave as FN_%s_%s_GIVEN_PARAM." % (
                          f["path"], o["name"], json.dumps(o["name"]), base, upper, json.dumps(o["name"]), base, upper),
                      "comptime FN_%s_%s_HANDLE_FAMILY = %d" % (base, upper, int(o["handle_family"])),
                      "comptime FN_%s_%s_GIVEN_PARAM = %s" % (base, upper, json.dumps(o.get("given_param") or ""))]
    return lines


def functions_text(plans):
    """mojo_api/functions_generated.mojo (pass 3, C_LIBRARY_PASS3_SPEC.md 4.5 and 5.5): each public function's path
    (the name mojolearn_function_find takes, found once) and each public constant a comptime can hold. The calls
    themselves go through the runtime's function call (lane A-MOJO, wave 3: mojo_api has no function call yet), so
    no wrapper is generated here; a constant that is a table is listed as not offered. (`plans`: the plans, or a
    manifest a test hands over, planned first.)"""
    if "words" not in plans:
        plans = plan.build_plans(plans)
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE MOJO ADAPTER\'S FUNCTIONS AND CONSTANTS, GENERATED (lane R2 GEN-3): the public path of each function',
           "of the core (FN_<MODULE>_<NAME>, for mojolearn_function_find) and each public constant a comptime holds",
           "(<MODULE>_<NAME>). Regenerate with python3 tools/ops/gen_member_schema.py && python3",
           "tools/ops/gen_adapters.py --lang mojo.", ""]
    left = []
    for f in plans["functions"]:
        if f.get("c_pending"):
            left.append("'%s': not served by the C library yet: %s" % (f["path"], f["c_pending"]))
    for c in plans["constants"]:
        if mojo_constant(c) is None:
            left.append("%s.%s: a table (tuple / dict) has no comptime form here" % (c["module"], c["name"]))
    if left:
        out.append("NOT OFFERED IN THIS PASS:")
        out += ["  " + x.replace('"""', "'''") for x in left]
    out += ['"""', ""]
    for f in plans["functions"]:
        if not f.get("c_pending"):
            out.append("#: %s" % f["doc"].replace("\n", " "))
            out.append("comptime %s = %s" % (fn_constant(f["path"]), json.dumps(f["path"])))
            for name in f["by_key_outputs"][:1]:
                # adapters4 (genfix4 G4-1): the output of one RESULT field per key (mojo_api/functions.mojo
                # function_call_by_key: its fields follow the visible outputs, each by its key); a function has one
                out.append("#: The output of %s that is one field per key: pass it to function_call_by_key." % f["path"])
                out.append("comptime %s = %s" % (fn_constant(f["path"], "_BY_KEY"), json.dumps(name)))
            out += function_forms_lines(f)
    for c in plans["constants"]:
        held = mojo_constant(c)
        if held is not None:
            renamed = (" " + names.renamed_doc(c["full"])) if constant_renamed(c) else ""
            out.append("#: %s%s" % (c["doc"].replace("\n", " "), renamed))
            out.append("comptime %s: %s = %s" % (constant_name(c), held[0], held[1]))
    return "\n".join(out) + "\n"


# ---- THE FUNCTION CONFORMANCE REPLAY (lane A2-R): mojo_api/function_conformance_generated.mojo from
# capi/tests/function_conformance.json (its cases INLINE, lane P3-W1B), called by mojo_api/tests/mojo_api_smoke.mojo
# through the runtime's function call (mojo_api/functions.mojo). One Mojo function per public function (its cases in
# straight-line code: the values, the arrays as typed list literals, the expectations), so no case data is parsed at
# run time.

FUNCTION_CASES_OUT = "src/mojo_api/function_conformance_generated.mojo"
MOJO_ARRAY = {"F32": ("Float32", "f32", "DType.float32"), "F64": ("Float64", "f64", "DType.float64"),
              "I32": ("Int32", "i32", None), "I64": ("Int64", "i64", None)}


def mojo_string(text):
    """A Mojo string literal of `text` (UTF-8 kept as is; backslash, quote and control characters escaped)."""
    out = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 32:
            out.append("\\x%02x" % ord(ch))
        else:
            out.append(ch)
    return '"%s"' % "".join(out)


def mojo_number(x, dtype_word):
    """A JSON number (or "inf" / "-inf" / "nan") as a Mojo literal of a float list (`dtype_word` DType.float32 /
    float64: repr() is the shortest text that reads back to the same double; the compiler rounds it once)."""
    if isinstance(x, str) or x != x or x in (float("inf"), float("-inf")):
        word = x if isinstance(x, str) else ("nan" if x != x else ("inf" if x > 0 else "-inf"))
        return {"inf": "inf[%s]()", "-inf": "-inf[%s]()", "nan": "nan[%s]()"}[word] % dtype_word
    return repr(float(x))


#: parity-api (2026-12-09): a case's TEXT that names a repository path. The conformance runners stand at the repository
#: root, but the Mojo adapter is packaged (packaging/native/stage.py) and its replay must run without a checkout: a
#: repository FILE is carried as its bytes and written into the scratch directory (core/verify_scratch.mojo, the core
#: verify's own) at replay time; an OUTPUT directory under build/ (a cache_dir) becomes a directory of the scratch
#: directory. Was: named_text(String("src/checks/oracle_fixtures/tokenizer_lm1/corpus.txt")), lm_corpus.prepare.
CASE_FILE_TOPS = ("src/",)
CASE_DIR_TOPS = ("build/",)


def case_path_value(text):
    """The named value of a case text naming a repository file or output directory, else None."""
    if text.startswith(CASE_FILE_TOPS):
        path = REPO / text
        if not path.is_file():
            raise ValueError("the case names the repository file %s, which does not exist" % text)
        return "named_text(_case_file(String(%s), String(\"%s\")))" % (
            mojo_string(text.replace("/", "_")), path.read_bytes().hex())
    if text.startswith(CASE_DIR_TOPS):
        return "named_text(_case_dir(String(%s)))" % mojo_string(text.replace("/", "_"))
    return None


def mojo_value(v):
    """A case's named value as the named-value helper of mojo_api/member.mojo the core reads as the same kind."""
    kind = v.get("kind")
    # lane FIX-TEMPLATES: each kind's own field read AS that kind (offer.py `stated_value`); a value that does not read
    # as its kind (or a kind with no named-value helper: was read as numbers) raises ValueError, which
    # function_cases_text turns into a LEFT line
    if kind in ("texts", "integers"):
        # W2-GEN: MOJOLEARN_VALUE_TEXTS 12 / _INTEGERS 11 (mojo_api/member.mojo named_texts / named_integers)
        items, why = plan.stated_value(kind, v.get(kind))
        if why:
            raise ValueError("the value %s: %s" % (v.get("key"), why))
        if kind == "texts":
            if not items:
                return "named_texts(List[String]())"
            return "named_texts(_texts([%s]))" % ", ".join("String(%s)" % mojo_string(x) for x in items)
        if not items:
            return "named_integers(List[Int64](), 0)"
        return "named_integers(_integers([%s]), 0)" % ", ".join("Int64(%d)" % x for x in items)
    if kind not in ("int", "float", "bool", "str", "None", "numbers"):
        raise ValueError("a case value of kind %r has no named-value helper in mojo_api/member.mojo" % (kind,))
    if kind == "float" and isinstance(v.get("number"), str):
        return "named_float(%s)" % mojo_number(v["number"], "DType.float64")  # "inf" / "-inf" / "nan"
    if kind in ("int", "float", "bool", "str"):
        field = {"int": "integer", "float": "number", "bool": "integer", "str": "text"}[kind]
        raw = v.get(field)
        if raw is None and kind in ("int", "bool"):
            raw = v.get("number", 0)
        if raw is None:
            raw = 0.0 if kind == "float" else ""
        raw, why = plan.stated_value(kind, raw)
        if why:
            raise ValueError("the value %s: %s" % (v.get("key"), why))
        if kind == "int":
            return "named_int(%d)" % raw
        if kind == "float":
            return "named_float(%s)" % mojo_number(raw, "DType.float64")
        if kind == "bool":
            return "named_bool(%s)" % ("True" if raw else "False")
        moved = case_path_value(raw)
        if moved:
            return moved
        return "named_text(String(%s))" % mojo_string(raw)
    if kind == "None":
        return "named_none()"
    items = ", ".join(mojo_number(x, "DType.float64") for x in v.get("tuple", []))
    return "named_numbers(List[Float64](%s))" % items if not v.get("tuple") else \
        "named_numbers(_numbers([%s]))" % items


def mojo_call_lines(tag, values, arrays):
    """The lines that build one call's keys / values / array keys / arrays (`keys_<tag>` ...)."""
    lines = ["    var keys_%s = List[String]()" % tag, "    var values_%s = List[SchemaValue]()" % tag,
             "    var akeys_%s = List[String]()" % tag, "    var arrays_%s = List[FunctionArray]()" % tag]
    for v in values:
        lines.append("    keys_%s.append(String(%s))" % (tag, mojo_string(v["key"])))
        lines.append("    values_%s.append(%s)" % (tag, mojo_value(v)))
    for j, a in enumerate(arrays):
        name = "a_%s_%d" % (tag, j)
        shape = a.get("shape")
        if shape is not None and len(shape) > 2:
            # W2: FunctionArray holds rows x cols only (mojo_api/functions.mojo): no rank above 2 (W2-CAPI's file)
            raise ValueError("array %s of shape %s: FunctionArray has no rank above 2" % (a["key"], shape))
        if a.get("dtype") in ("TEXT", "text"):
            # W2: a TEXT array (labels; rows values), FunctionArray.text packs them once
            if a["data"]:
                lines.append("    var %s: List[String] = [%s]" % (name, ", ".join(
                    "String(%s)" % mojo_string(x) for x in a["data"])))
            else:
                lines.append("    var %s = List[String]()" % name)
            lines.append("    akeys_%s.append(String(%s))" % (tag, mojo_string(a["key"])))
            lines.append("    arrays_%s.append(FunctionArray.text(%s))" % (tag, name))
            continue
        if a.get("dtype") not in MOJO_ARRAY:
            raise ValueError("array %s of dtype %s: FunctionArray has no such element type (W2-CAPI's "
                             "mojo_api/functions.mojo)" % (a["key"], a.get("dtype")))
        elem, maker, dword = MOJO_ARRAY[a["dtype"]]
        if a["data"]:
            data = ", ".join(mojo_number(x, dword) if dword else str(int(x)) for x in a["data"])
            lines.append("    var %s: List[%s] = [%s]" % (name, elem, data))
        else:
            lines.append("    var %s = List[%s]()" % (name, elem))
        lines.append("    akeys_%s.append(String(%s))" % (tag, mojo_string(a["key"])))
        # the list is MOVED into the array (mojo_api/functions.mojo FunctionArray: no copy of the elements)
        lines.append("    arrays_%s.append(FunctionArray.%s(%s^, %d, %d))" % (tag, maker, name, a["rows"],
                                                                          a.get("cols", 0)))
    return lines


def left_print(text):
    """A LEFT line of the generated replay: printed when it runs (lane FIX-TEMPLATES)."""
    return '    print(String(%s))' % mojo_string("function conformance: LEFT: " + " ".join(str(text).split()))


def case_lines(path, k, c, fc):
    """The lines that replay inline case k of a function (its call, then its refusal or its expectations and the
    second call); raises ValueError / KeyError for a case Mojo cannot pass (the caller LEFTs it)."""
    tag = "c%d" % k
    what = mojo_string("%s case %d (%s)" % (path, k, c.get("source") or ""))
    out = mojo_call_lines(tag, c.get("values", []), c.get("arrays", []))
    if c.get("refusal"):
        out.append("    _refused(fid, keys_%s, values_%s, akeys_%s, arrays_%s, String(%s), String(%s))" % (
            tag, tag, tag, tag, mojo_string(c["refusal"]), what))
        return out
    for x in c.get("expect", []):
        # W2: an expectation of a dtype FunctionOutputs holds as float64 only, or of a rank above 2, is LEFT (raised)
        if x.get("dtype") not in (None, "F32", "F64", "I32", "I64", "U8", "U32", "I8", "TEXT"):
            raise ValueError("expectation %s of dtype %s: FunctionOutputs holds float64 values" % (
                x["name"], x["dtype"]))
        if x.get("shape") is not None and len(x["shape"]) > 2:
            raise ValueError("expectation %s of shape %s: FunctionOutputs holds rows x cols" % (x["name"], x["shape"]))
    out.append("    var out_%s = function_call(fid, keys_%s, values_%s, akeys_%s, arrays_%s)" % (
        tag, tag, tag, tag, tag))
    for j, x in enumerate(c.get("expect", [])):
        want = "want_%s_%d" % (tag, j)
        if x.get("text") is not None or x.get("dtype") == "TEXT":
            # W2: an exact TEXT expectation (FunctionOutputs.text: its values split at their NULs)
            text = x.get("text")
            if isinstance(text, str):
                # the field's exact bytes: its values, each ended by a NUL (one value when it holds none)
                texts = text.split("\x00")
                if len(texts) > 1 and texts[-1] == "":
                    texts = texts[:-1]
            elif isinstance(text, list):
                texts = text
            else:
                texts = x.get("values", [])
            if texts:
                out.append("    var %s: List[String] = [%s]" % (want, ", ".join(
                    "String(%s)" % mojo_string(str(t)) for t in texts)))
            else:
                out.append("    var %s = List[String]()" % want)
            out.append("    _expect_text(out_%s, String(%s), %s, String(%s))" % (
                tag, mojo_string(x["name"]), want, what))
            continue
        if x.get("shape") is not None and len(x["shape"]) in (1, 2):
            # W2: the expectation's extents against the output's rows x cols (cols 0: a vector)
            shape = [int(s) for s in x["shape"]]
            rows, cols = (shape[0], shape[1]) if len(shape) == 2 else (shape[0], 0)
            out.append("    _expect_shape(out_%s, String(%s), %d, %d, String(%s))" % (
                tag, mojo_string(x["name"]), rows, cols, what))
        if x["values"]:
            out.append("    var %s: List[Float64] = [%s]" % (want, ", ".join(
                mojo_number(v, "DType.float64") for v in x["values"])))
        else:
            out.append("    var %s = List[Float64]()" % want)
        out.append("    _expect(out_%s, String(%s), %s, %s, String(%s))" % (
            tag, mojo_string(x["name"]), want, mojo_number(x.get("tolerance", 0), "DType.float64"), what))
    if fc.get("twice", True):
        out.append("    _twice(out_%s, function_call(fid, keys_%s, values_%s, akeys_%s, arrays_%s), "
                   "String(%s))" % (tag, tag, tag, tag, tag, what))
    return out


def function_cases_text(function_conformance, plans):
    """mojo_api/function_conformance_generated.mojo: `run_function_conformance()` replays every function's unknown
    keyword, stated refusal and inline cases (each refused with its exact text, or each expected output within its
    tolerance, 0 the same bits, and the same call twice the same bits), and prints each skip with its reason."""
    schema_hash = plans["words"]["schema_hash"]
    doc = function_conformance or {"schema_hash": schema_hash, "functions": []}
    paths = {f["path"] for f in plans["functions"] if not f.get("c_pending")}
    by_path = {f["path"]: f for f in plans["functions"]}
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/tests/function_conformance.json; do not edit.",
           '"""THE PUBLIC FUNCTIONS\' CONFORMANCE CASES, REPLAYED FROM MOJO (lane A2-R): one function per public function',
           "of capi/tests/function_conformance.json, its inline cases as straight-line calls through mojo_api/functions.mojo;",
           "`run_function_conformance()` (mojo_api/tests/mojo_api_smoke.mojo calls it) raises at the first difference.",
           '"""',
           "from std.math import inf, nan",
           "from core.member_schema_types import SchemaValue",
           "from mojo_api.member import (",
           "    named_int, named_float, named_bool, named_text, named_none, named_numbers, named_texts, named_integers,",
           ")",
           "from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call",
           "from core.verify_scratch import verify_scratch_dir, verify_scratch_write",
           "from core.verify_types import verify_hex_bytes",
           "",
           "#: The schema the cases were generated from (the manifest's; mojolearn_core_schema_hash of the core).",
           "comptime FUNCTION_CONFORMANCE_SCHEMA_HASH = %d" % int(doc.get("schema_hash", schema_hash)),
           "",
           "",
           "def _numbers(values: List[Float64]) -> List[Float64]:",
           "    return values.copy()",
           "",
           "",
           "def _texts(values: List[String]) -> List[String]:",
           "    return values.copy()",
           "",
           "",
           "def _integers(values: List[Int64]) -> List[Int64]:",
           "    return values.copy()",
           "",
           "",
           "def _case_file(name: String, bytes_hex: String) raises -> String:",
           '    """A case\'s input file (its bytes as hex, read from the repository at generation) written into the scratch',
           "    directory (core/verify_scratch.mojo); its path. The replay needs no checkout (parity-api).",
           '    """',
           "    return verify_scratch_write(name, verify_hex_bytes(bytes_hex))",
           "",
           "",
           "def _case_dir(name: String) raises -> String:",
           '    """A case\'s output directory (a cache_dir) as a directory of the scratch directory; its path."""',
           "    return verify_scratch_dir() + \"/\" + name",
           "",
           "",
           "def _expect_text(outs: FunctionOutputs, name: String, want: List[String], what: String) raises:",
           '    """A TEXT output, value for value (W2: the exact text)."""',
           "    var got = outs.text(name)",
           "    if len(got) != len(want):",
           '        raise Error("function conformance: " + what + " " + name + ": " + String(len(got)) + " texts, expected "',
           "            + String(len(want)))",
           "    for i in range(len(want)):  # small-loop(one expectation's texts, a test)",
           "        if got[i] != want[i]:",
           '            raise Error("function conformance: " + what + " " + name + "[" + String(i) + "] = " + got[i]',
           '                + ", expected " + want[i])',
           "",
           "",
           "def _expect_shape(outs: FunctionOutputs, name: String, rows: Int, cols: Int, what: String) raises:",
           '    """An output\'s rows x cols (cols 0: a vector; W2: the expectation\'s "shape")."""',
           "    var k = outs.index(name)",
           "    if k < 0 or not outs.present[k]:",
           '        raise Error("function conformance: " + what + ": no output " + name)',
           "    if outs.rows[k] != rows or outs.cols[k] != cols:",
           '        raise Error("function conformance: " + what + " " + name + " is " + String(outs.rows[k]) + " x "',
           '            + String(outs.cols[k]) + ", expected " + String(rows) + " x " + String(cols))',
           "",
           "",
           "def _same(a: Float64, b: Float64) -> Bool:",
           '    """The same value (NaN equals NaN: the bits of a NaN the core writes are its own)."""',
           "    return a == b or (a != a and b != b)",
           "",
           "",
           "def _refused(fid: Int, keys: List[String], values: List[SchemaValue], akeys: List[String],",
           "             arrays: List[FunctionArray], text: String, what: String) raises:",
           "    var got = String(\"\")",
           "    try:",
           "        _ = function_call(fid, keys, values, akeys, arrays)",
           "    except error:",
           "        got = String(error)",
           "    if got.byte_length() == 0:",
           '        raise Error("function conformance: " + what + " was not refused (expected: " + text + ")")',
           "    if got != text:",
           '        raise Error("function conformance: " + what + " refused with \\"" + got + "\\", expected \\"" + text + "\\"")',
           "",
           "",
           "def _expect(outs: FunctionOutputs, name: String, want: List[Float64], tolerance: Float64, what: String) raises:",
           "    var got = outs.get(name)",
           "    if len(got) != len(want):",
           '        raise Error("function conformance: " + what + " " + name + ": " + String(len(got)) + " elements, expected "',
           "            + String(len(want)))",
           "    for i in range(len(want)):  # small-loop(one expectation's elements, a test)",
           "        var good: Bool",
           "        if tolerance == 0.0 or want[i] != want[i]:",
           "            good = _same(got[i], want[i])  # a NaN expectation is met by a NaN at any tolerance",
           "        elif want[i] == inf[DType.float64]() or want[i] == -inf[DType.float64]():",
           "            good = got[i] == want[i]",
           "        else:",
           "            good = abs(got[i] - want[i]) <= tolerance",
           "        if not good:",
           '            raise Error("function conformance: " + what + " " + name + "[" + String(i) + "] = " + String(got[i])',
           '                + ", expected " + String(want[i]) + " (tolerance " + String(tolerance) + ")")',
           "",
           "",
           "def _twice(a: FunctionOutputs, b: FunctionOutputs, what: String) raises:",
           '    """The same call twice: the same outputs, bit for bit."""',
           "    for k in range(len(a.names)):  # small-loop(the outputs, a test)",
           "        if a.present[k] != b.present[k] or len(a.values[k]) != len(b.values[k]):",
           '            raise Error("function conformance: " + what + ": two calls differ in " + a.names[k])',
           "        for i in range(len(a.values[k])):  # small-loop(one output's elements, a test)",
           "            if not _same(a.values[k][i], b.values[k][i]):",
           '                raise Error("function conformance: " + what + ": two calls differ in " + a.names[k] + "["',
           '                    + String(i) + "]")']
    runs = []
    for n, fc in enumerate(doc.get("functions", [])):
        path = fc["function"]
        fn = "_function_%d" % n
        runs.append(fn)
        out += ["", "", "def %s() raises -> Int:" % fn, '    """%s"""' % path.replace('"', "'")]
        if fc.get("skip") or path not in paths:
            reason = fc.get("skip") or "not served by the C library (capi/mojolearn_api.json)"
            out += ['    print("function conformance: skip %s: " + String(%s))' % (path, mojo_string(reason)),
                    "    return 0"]
            continue
        f = by_path[path]
        required = sum(1 for a in f["arrays"] if not a.get("optional"))
        out.append("    var fid = function_id(String(%s))" % mojo_string(path))
        out.append("    var replayed = 0")
        # lane FIX-TEMPLATES: every case's lines are made first; a case (or the stated refusal) Mojo cannot pass is
        # LEFT (a printed line with its reason), the others replay; never a raise
        cases, made, left_lines = fc.get("cases", []), {}, []
        for k, c in enumerate(cases):
            try:
                made[k] = case_lines(path, k, c, fc)
            except (ValueError, TypeError, KeyError) as why:
                left_lines.append(left_print("%s: case %d (%s): %s" % (path, k, c.get("source") or "", why)))
        good = [c for k, c in enumerate(cases) if k in made and not c.get("refusal")]
        base = good[0] if good else {"values": [], "arrays": []}
        out += left_lines
        if required > 0 and not good:
            out.append('    print("function conformance: %s takes %d arrays and has no succeeding case: the unknown '
                       'keyword and the stated refusal are not replayed")' % (path, required))
        else:
            out += mojo_call_lines("kw", base["values"], base["arrays"])
            out.append('    keys_kw.append(String("bogus"))')
            out.append("    values_kw.append(named_bool(True))")
            out.append("    _refused(fid, keys_kw, values_kw, akeys_kw, arrays_kw, String(%s), String(%s))" % (
                mojo_string(fc.get("unknown_keyword", "")), mojo_string(path + " unknown keyword")))
            r = fc.get("refusal")
            if r:
                # the stated value read as its kind (offer.py `stated_case_value`: kind int, value "3", the int 3)
                stated, why = plan.stated_case_value(r["param"], r["kind"], r.get("value"))
                lines = None
                if stated is not None:
                    given = [v for v in base["values"] if v["key"] != r["param"]]
                    given.append(stated)
                    try:
                        lines = mojo_call_lines("st", given, base["arrays"])
                    except (ValueError, TypeError, KeyError) as error:
                        why = str(error)
                if lines is None:
                    out.append(left_print("%s: its stated refusal: %s" % (path, why)))
                else:
                    out += lines
                    out.append("    _refused(fid, keys_st, values_st, akeys_st, arrays_st, String(%s), String(%s))" % (
                        mojo_string(r["text"]), mojo_string(path + " stated refusal")))
        for k in sorted(made):
            out += made[k]
            out.append("    replayed += 1")
        if fc.get("owes_case"):
            out.append('    print("function conformance: %s owes a case (no inline case in the schema)")' % path)
        out.append("    return replayed")
    out += ["", "", "def run_function_conformance() raises -> Int:",
            '    """Every function\'s cases (module note); the number of cases replayed."""',
            "    var replayed = 0"]
    out += ["    replayed += %s()" % fn for fn in runs]
    out.append("    return replayed")
    return "\n".join(out) + "\n"


def render(manifest, conformance, function_conformance=None):
    # `function_conformance` (lane P3-W1B): capi/tests/function_conformance.json, handed over by gen_adapters.py;
    # lane A2-R: its cases replayed from Mojo (mojo_api/function_conformance_generated.mojo, `function_cases_text`)
    # the manifest is read once (plan.build_plans); everything below renders plans
    plans = plan.build_plans(manifest, conformance, function_conformance)
    conformance, function_conformance = plans["conformance"], plans["function_conformance"]
    estimators, left = mojo_offered(plans)
    # lane wire-gen (C56): "<Class>.<method>" is a static constructor of <Class> (made by the ENTRY's name)
    constructors = {}
    for e in [x for x in estimators if x["constructs"]]:
        cls, method = e["constructs"]
        constructors.setdefault(cls, []).append((e, method))
    estimators = [x for x in estimators if not x["constructs"]]
    for cls, items in constructors.items():
        if cls not in {x["name"] for x in estimators}:
            left += [(e["name"], None, "its class %s has no Mojo struct here" % cls) for e, _ in items]
    left += construct_left(estimators, conformance)
    ops = op_names(estimators)
    # the structs first (ABI 11: a record a struct cannot hold is LEFT into the header written after them)
    out, records = [], {}
    for e in estimators:
        attrs = {a["name"]: a for a in e["attributes"]}
        # (lane adapter-names: the struct's Mojo name, mojo_name of kind estimator; strings keep the class name)
        sname = mojo_name(e["name"], "estimator")
        struct_doc = e["doc"].rstrip(".") + ("" if sname == e["name"] else ". " + names.renamed_doc(e["name"]))
        out += ["", "", "struct %s(Movable):" % sname,
                '    """%s"""' % struct_doc,
                "", "    var member: Member", ""]
        out += init_text(e)
        for ce, method in constructors.get(e["name"], []):
            cname = mojo_name(method, "method")
            out += core_name_docs([
                "", "    @staticmethod",
                "    def %s(var keys: List[String], var values: List[SchemaValue]) raises -> %s:" % (cname, sname),
                '        """Python\'s %s.%s(...): made by that constructor\'s name from named values (its params %s; '
                'the core checks them)."""' % (e["name"], method, ", ".join(p["name"] for p in ce["params"])
                                               or "none"),
                "        return %s(wrapped=Member(String(%s), keys^, values^))" % (sname, json.dumps(ce["name"]))],
                method, cname)
        cw = e.get("construct_with_method")
        if cw is not None:
            # lane wire-gen2 (nn3 construct_with): Python's constructor takes a dict of arrays (CausalLM(plan, weights),
            # a block's state dict) that the core receives through this method's array block
            named = bool(cw.get("arrays_named"))
            out += ["", "    @staticmethod",
                    "    def with_arrays(var keys: List[String], var values: List[SchemaValue], array_keys: List[String], "
                    "arrays: List[MemberMatrix]) raises -> %s:" % sname,
                    '        """Python\'s %s(...) with its arrays: made by name from the named values, then the arrays '
                    'handed to %s (%s)."""' % (e["name"], cw["name"], "by the caller's names" if named
                                               else "in its declared order; array_keys unread"),
                    "        var made = %s(wrapped=Member(String(%s), keys^, values^))" % (sname,
                                                                                        json.dumps(e["name"])),
                    "        var words = List[Int64]()",
                    "        var flags = List[Bool]()"]
            if named:
                out.append("        _ = made.member.call_admit_named(%s, %d, List[String](), List[SchemaValue](), "
                           "arrays, array_keys, flags, words)" % (op_word(cw), cw["query"] if cw.get("query") is not None
                                                                  else -1))
            else:
                out.append("        _ = made.member.call_admit(%s, %d, List[String](), List[SchemaValue](), arrays, "
                           "flags, words)" % (op_word(cw), cw["query"] if cw.get("query") is not None else -1))
            out.append("        return made^")
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        for m in e["offered_methods"]:
            out.append("")
            # ABI 11: the method's PUBLIC name (offer.public_name: MCMC's fit is Python's run), a protocol's own
            # (mojo_field: a public name that is a Mojo word, `read`, `match`, ..., takes "_value"; lane adapter-fix)
            # (lane adapter-split-key: the estimator's name for a split method's refusal text, plan.split_refusal)
            # (lane adapter-names: method_ident, mojo_name of kind method; a renamed method's docs give its core name)
            mname = method_ident(m)
            out += core_name_docs(method_text(dict(m, name=mname, estimator_name=e["name"]),
                                              fit_params, tables=bool(e.get("text_x"))), m["public"],
                                  mojo_name(m["public"], "method"))
            if m["result_object_given"]:
                # ABI 11 (STL fit's DecomposeResult): Python's fit returns the object; here it is read after the fit
                ro_attrs = m["result_object_attributes"]
                cls = mojo_name(m["result_object_class"] or "Result", "type")
                try:
                    read = record_fields([(x, ("attr", x)) for x in ro_attrs], attrs)
                    record_struct_text(records, cls, read)
                except ValueError as why:
                    left.append((e["name"], m["name"], "its result object %s: %s" % (cls, why)))
                    continue
                out.append("")
                out += record_reader_text(mojo_name(snake(cls), "method"), cls, read,
                                          "Python's %s of the last %s: the fitted state's %s, "
                                          "read once." % (cls, m["public"], ", ".join(ro_attrs)))
        for m in e.get("named_methods", []):
            out.append("")
            out += core_name_docs(named_method_text(m), m["public"], mojo_name(m["public"], "method"))
        for m in e.get("admit_methods", []):
            out.append("")
            out += core_name_docs(admit_method_text(m), m["public"], mojo_name(m["public"], "method"))
        for m in e["offered_methods"]:
            if m["sparse_output"] in ("same", "csr") and m["call_form"] != "admit":
                # lane adapt2 (C60 "output" "same" / "csr", contract A3.6): a SparseInput X answered in CSR form (its
                # RESULT fields data / indices / indptr / shape; indices absent: X's own structure)
                name = method_ident(m)
                out += ["", "    def %s_sparse(mut self, x: SparseInput) raises -> CSRAnswer:" % name,
                        '        """`%s` of a sparse X: the answer in CSR form (CSRAnswer: data, and indices / indptr / '
                        'shape where the core gives them; none: X\'s own structure)."""' % name,
                        "        return CSRAnswer(self.member.call_result(%s, %d, x.matrix(), MemberMatrix(), "
                        "MemberMatrix(), List[String](), List[SchemaValue]()))" % (
                            op_word(m), m["query"] if m.get("query") is not None else -1)]
        for a in e["offered_attributes"]:
            if a["compose_given"]:
                # ABI 11 (seqss SN6): Python's composed object (monitor_) as a struct of its reads
                c = a["compose"]
                cls = mojo_name(c["class"] or a["name"], "type")
                fields = ([(k, ("attr", v)) for k, v in c["fields"]] +
                          [(k, ("param", v)) for k, v in c["params"]])
                try:
                    read = record_fields(fields, attrs)
                    record_struct_text(records, cls, read)
                except ValueError as why:
                    left.append((e["name"], a["name"], "Python's %s object: %s" % (cls, why)))
                    continue
                out.append("")
                aname = mojo_name(a["name"], "attribute")
                out += core_name_docs(record_reader_text(aname, cls, read,
                                                         "%s: Python's %s object, each field read once." % (
                                                             (a.get("doc") or a["name"]).rstrip("."), cls)),
                                      a["name"], aname)
                continue
            out.append("")
            out += attribute_lines(a)
        # ABI 11 (decision (m)): a model file of THIS class (its class checked by the core's record), the clone as this
        # struct; save and load only where the model file serves the class (manifest "model_file", true when absent)
        if e["model_file"] is not False:
            fmt = (" (format %s)" % e["model_format"]) if e.get("model_format") else ""
            out += ["", "    @staticmethod", "    def load(bytes: List[UInt8]) raises -> Self:",
                    '        """A fitted %s from a model file\'s bytes%s (`save`, or the Python package\'s save); a file '
                    'of another class is refused in words."""' % (e["name"], fmt),
                    "        var member = Member.load(bytes)",
                    "        if member.estimator() != %s:" % json.dumps(e["name"]),
                    '            raise Error("ValueError: mojolearn Mojo API: this model file holds a " + '
                    'member.estimator() + ", not a %s")' % e["name"],
                    "        return Self(wrapped=member^)"]
        else:
            left.append((e["name"], None, "save / load: the model file does not serve this class"))
        out += ["", "    def clone(self) raises -> Self:",
                '        """scikit-learn\'s clone: a new unfitted %s of the same parameters."""' % e["name"],
                "        return Self(wrapped=self.member.clone())"]
        if any(i["name"] == "y" and i.get("labels") for m in e["offered_methods"] for i in m["inputs"]):
            # TEXT labels (lane A2-R): the classes_ of a fit on text labels, in the core's order (Python's sort of str:
            # by code point). adapters3 (rows 5, 7): read from the core's classes_ when asked (its TEXT bytes split at
            # the NULs), no copy kept in the Member
            out += ["", "    def classes_text(self) raises -> List[String]:",
                    '        """classes_ of a fit on TEXT labels: the labels sorted by code point, as Python sorts str."""',
                    '        return text_values(self.member.attribute("classes_"))']
        # ABI 7 (lane CAPI-DEVICES): the identity digest, and the columns and modes the family has kernels for
        out += ["", "    def digest(self) raises -> String:",
                '        """The fitted digest (64 lowercase hex digits; core/fitted_digest.mojo): the same fit gives the '
                'same digest on every column."""',
                "        return self.member.digest()",
                # ABI 10 (lane A3-R): the training digest, what the state runs on, the model file's bytes
                "", "    def training_digest(self) raises -> String:",
                '        """The training digest (64 lowercase hex digits over the training records)."""',
                "        return self.member.training_digest()",
                # (audit-a3-r: the core's ONE word tables, core/member_used.mojo over core/device_route.mojo, not a
                # second copy here: audit P3-F9 removed the last one)
                "", "    def numeric_mode_used(self) -> String:",
                '        """Python\'s numeric_mode_used(): "identical" or "fast"."""',
                "        return member_used_mode_name(self.member.used()[2])",
                "", "    def vendor_used(self) raises -> String:",
                '        """Python\'s vendor_used(): "cpu", "metal", "cuda" or "hip"."""',
                "        return member_used_vendor_name(self.member.used()[1])"]
        if e["model_file"] is not False:
            out += ["", "    def save(self) raises -> List[UInt8]:",
                    '        """The model file\'s bytes (the Python package\'s format); `load` reads them back."""',
                    "        return self.member.save()"]
        out += ["", "    @staticmethod", "    def devices() -> List[String]:",
                '        """The devices this estimator\'s family has kernels for (the manifest\'s); a binary runs one '
                'column: the CPU with -D MOJOLEARN_COLUMN_CPU, else its accelerator target\'s GPU."""',
                "        var names: List[String] = [%s]" % ", ".join(json.dumps(d) for d in e["devices"]),
                "        return names^",
                "", "    @staticmethod", "    def modes() -> List[String]:",
                '        """The numeric modes its family has kernels for (the manifest\'s); a binary runs its compiled '
                'mode."""',
                "        var names: List[String] = [%s]" % ", ".join(json.dumps(m) for m in e["modes"]),
                "        return names^"]
    head = ["# SPDX-License-Identifier: Apache-2.0",
            "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
            '"""THE MOJO ADAPTER\'S ESTIMATORS, GENERATED (lane ADAPTER-GEN; Mojolearn is beta): one struct per schema',
            "estimator over the runtime's `Member` (mojo_api/member.mojo), made BY NAME from the core schema (its",
            "defaults, checks, refusal texts and stages, as the C API), with the Python class's parameter names, order and",
            "defaults; one method per schema method; one typed accessor per fitted attribute (read by name). Data:",
            "row-major `List[Float32]` with its (rows, cols); class codes `List[Int32]` (0 .. classes-1) with their class",
            "count. Positions (row, column, node) are 0-based, as Python's. Regenerate with",
            "python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang mojo.",
            "",
            "One public call is one member operation (serial by nature; the member's RUN is parallel inside).",
            ""]
    head += [line.replace('"""', "'''") for line in plan.header_lines(left, "")]
    head += ['"""',
             "from std.collections import Optional",
             "from core.member_abi import (",
             "    MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32,",
             "    %s," % ", ".join("MEMBER_OP_" + op for op in ops),
             ")",
             "from core.member_schema_types import SchemaValue, SCHEMA_OP_NAMES",
             "from core.member_used import member_used_mode_name, member_used_vendor_name",
             "from core.member_labels import MEMBER_CLASSES_LABELS, MEMBER_CLASSES_GIVEN",
             "from mojo_api.member import (",
             "    Member, Value, f32_matrix, i32_matrix, labels_matrix, weights_matrix, out_matrix, apply_float32,",
             "    text_values,",
             "    apply_int32, apply_float64, query_float32, query_float64, query_int32,",
             "    named_bool, named_int, named_float, named_text, named_opt_int, named_opt_float, named_opt_text,",
             "    named_numbers, named_array, named_dict, named_integers, named_texts, NamedOutputs,",
             "    named_tensors, named_bytes,",
             # lane adapt2: None at a construction, a list of tuples' texts, a sparse X and its CSR answer
             "    named_none, named_tuple_texts, SparseInput, CSRAnswer,",
             # lane forms-b: the NN blocks' lent float32 state (pinned by the Member) and a CSR record attribute
             "    lend_f32, CSRRecord,",
             # lane forms-c: THE TABLE X (the table overloads of a text_x estimator's x_table methods)
             "    Table,",
             # lane adapter-split-key: a split method's per-output form
             "    split_columns_float32, split_columns_float64,",
             ")",
             "from std.memory import ArcPointer",
             "",
             "#: The schema these structs were generated from (mojolearn_core_schema_hash of the core built with them).",
             "comptime MOJO_API_SCHEMA_HASH = %d" % plans["words"]["schema_hash"]]
    if plans["words"]["package_version"]:
        head += ["", "#: The Mojolearn version these structs were generated with (the manifest's package_version).",
                 "comptime MOJO_API_PACKAGE_VERSION = %s" % json.dumps(plans["words"]["package_version"])]
    for cls in records:
        head += records[cls][1]
    out += split_cases_text(conformance, estimators)
    files = {OUT: "\n".join(head + out) + "\n", FUNCTIONS_OUT: functions_text(plans),
             FUNCTION_CASES_OUT: function_cases_text(function_conformance, plans)}
    verify = verify_text(plans["verify"])
    if verify:
        files[VERIFY_OUT] = verify  # ABI 12 (lane CORE-VERIFY)
    return files


def split_cases_text(conformance, estimators):
    """Lane adapter-split-key: capi/tests/conformance.json "split_outputs" (split_by_attribute) as one generated
    function, `run_split_conformance() raises -> Int`: each case fits its struct on the rows x outputs y (the Member's
    fit with the y matrix as given: the generated fit takes one label column) and calls the method's per-output form
    (`<method>_outputs`), raising on a wrong part count or shape; a one-output fit must give one part, the whole. Its
    answer is the cases replayed; mojo_api/tests/mojo_api_smoke.mojo calls it."""
    by_name = {e["name"]: e for e in estimators}
    out = ["", "", "def run_split_conformance() raises -> Int:",
           '    """The per-output cut of a split method (split_by_attribute, lane adapter-split-key), replayed through the',
           '    generated structs: the cases replayed (a wrong part raises in words)."""',
           "    var replayed = 0"]
    for c in conformance.get("split_outputs") or []:
        e = by_name.get(c["estimator"])
        m = None
        if e is not None:
            m = next((x for x in e.get("offered_methods", e.get("methods", []))
                      if x["name"] == c["method"] and mojo_split_offered(x)), None)
        if m is None:
            out.append("    # LEFT: %s.%s: no Mojo per-output form" % (c["estimator"], c["method"]))
            continue
        nested = c.get("nested")
        if nested is not None and by_name.get(nested["estimator"]) is None:
            out.append("    # LEFT: %s.%s: its nested base %s has no Mojo struct" % (
                c["estimator"], c["method"], nested["estimator"]))
            continue
        rows, cols, t = int(c["rows"]), int(c["cols"]), int(c["outputs"])
        what = json.dumps("%s.%s" % (c["estimator"], c["method"]))
        first = [c["y"][i * t] for i in range(rows)]
        out += ["    if True:",
                "        var x: List[Float32] = [%s]" % ", ".join(repr(float(v)) for v in c["x"]),
                "        var y: List[Float64] = [%s]" % ", ".join(repr(float(v)) for v in c["y"]),
                "        var first: List[Float64] = [%s]" % ", ".join(repr(float(v)) for v in first),
                "        var counts: List[Int] = [%s]" % ", ".join(str(int(k)) for k in c["counts"])]
        if nested is not None:
            # lane fault-arms (2026-12-09): a META's case made from a nested base handle (split_cases "nested"): the
            # base struct made with its defaults, handed as an ESTIMATOR value (Member.estimator_value: its state-table
            # entry minted once, as the C library resolves a caller's handle) under the nested param, the META made by
            # name through the generated `wrapped=` constructor; the base is named again after the last call so it
            # lives as long as the META that names it
            out += ["        var base = %s()" % mojo_name(nested["estimator"], "estimator"),
                    "        var nested_keys = List[String]()",
                    "        nested_keys.append(String(%s))" % json.dumps(nested["param"]),
                    "        var nested_values = List[SchemaValue]()",
                    "        nested_values.append(base.member.estimator_value())",
                    "        var m = %s(wrapped=Member(String(%s), nested_keys^, nested_values^))" % (
                        mojo_name(e["name"], "estimator"), json.dumps(e["name"]))]
        else:
            out += ["        var m = %s()" % mojo_name(e["name"], "estimator")]
        out += [
                "        m.member.fit(f32_matrix(x, %d, %d, \"X\"), MemberMatrix(Int(y.unsafe_ptr()), %d, %d, MEMBER_F64),"
                % (rows, cols, rows, t),
                "                     MemberMatrix(), MEMBER_CLASSES_GIVEN)",
                "        _ = len(y)  # (y is read through its address above: kept alive past the fit)",
                "        var parts = m.%s_outputs(x, %d, %d)" % (method_ident(m), rows, cols),
                # (the SPLIT rule: the one-array form refuses a fit of several outputs, naming this method)
                "        var refused = False",
                "        try:",
                "            _ = m.%s(x, %d, %d)" % (method_ident(m), rows, cols),
                "        except:",
                "            refused = True",
                "        if not refused:",
                "            raise Error(String(%s) + \": the one-array form answered a fit of several outputs\")" % what,
                "        if len(parts) != len(counts):",
                "            raise Error(String(%s) + \": \" + String(len(parts)) + \" parts, want \" + String(len(counts)))"
                % what,
                "        for j in range(len(parts)):  # small-loop(the fit's outputs)",
                "            if len(parts[j]) != %d * counts[j]:" % rows,
                "                raise Error(String(%s) + \": part \" + String(j) + \" holds \" + String(len(parts[j]))"
                " + \" values\")" % what]
        if c.get("whole", True):
            # (split_cases "whole" false: a META fits only a rows x outputs label matrix, so no one-output fit)
            out += ["        var one = %s()" % mojo_name(e["name"], "estimator"),
                    "        one.fit(x, first, %d, %d)" % (rows, cols),
                    "        var whole = one.%s_outputs(x, %d, %d)" % (method_ident(m), rows, cols),
                    "        if len(whole) != 1 or len(whole[0]) != %d * counts[0]:" % rows,
                    "            raise Error(String(%s) + \": one output gives \" + String(len(whole)) + \" parts\")"
                    % what]
        if nested is not None:
            out += ["        _ = base.member.state  # the nested base lives as long as the META that names it"]
        out += ["        replayed += 1"]
    out += ["    return replayed"]
    return out


#: ABI 12 (lane CORE-VERIFY): the Mojo adapter's verify (core-side: it calls the core verify directly, as the C library's
#: mojolearn_verify_run does, and reads its RESULT through core/result_store.mojo)
VERIFY_OUT = "src/mojo_api/verify_generated.mojo"


def verify_text(verify):
    """mojo_api/verify_generated.mojo: `verify(tamper)` and `verify_coverage()` from the manifest's "verify" tables: one
    call each (core/core_verify.mojo `verify_run_report` / `verify_coverage_report`, the report's RESULT read by name),
    one struct row per lane, the outcome and kind codes as the manifest's words. Nothing is compared or hashed here.
    "" for a manifest without the tables."""
    if not verify:
        return ""

    def words(table):
        ordered = sorted(table.items(), key=lambda kv: kv[1])
        if [code for _, code in ordered] != list(range(len(ordered))):
            raise ValueError("the manifest's verify words are not codes 0 .. n - 1: %s" % table)
        return "[%s]" % ", ".join("String(%s)" % mojo_string(w) for w, _ in ordered)

    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE CORE VERIFY FOR MOJO (ABI 12, lane CORE-VERIFY): `verify(tamper)` runs every lane of the core verify',
           "(core/core_verify.mojo) on this binary's column and answers one row per lane; `verify_coverage()` lists which",
           "estimators and functions it covers. The core compares and hashes; this reads the report. THREADS: as every",
           "call of this adapter, the caller serializes it (it makes, fits and frees states of kinds without GIL_FREE).",
           "Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang mojo.",
           '"""',
           "from core.core_verify import verify_run_report, verify_coverage_report",
           "from core.process_setup import process_setup",
           "from core.result_store import result_at, result_field, result_release",
           "from mojo_api.member import text_values", "",
           "comptime VERIFY_TAMPER = %d" % verify["tamper"], "", "",
           "def _verify_texts(handle: Int, name: String) raises -> List[String]:",
           '    """A TEXT field of the report, split at its NULs."""',
           "    var kept = result_at(handle)",
           "    ref field = kept[].arrays[result_field(kept, name)]",
           "    return text_values(field.data)", "", "",
           "def _verify_ints(handle: Int, name: String) raises -> List[Int64]:",
           '    """An int64 field of the report."""',
           "    var kept = result_at(handle)",
           "    ref field = kept[].arrays[result_field(kept, name)]",
           "    var n = field.count()",
           "    var out = List[Int64](capacity=n)",
           "    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))",
           "    for i in range(n):  # small-loop(the report's rows: one a lane)",
           "        out.append(words[i])",
           "    return out^", "", "",
           "def _verify_word(words: List[String], code: Int64) -> String:",
           "    if code >= 0 and Int(code) < len(words):",
           "        return words[Int(code)].copy()",
           '    return String("unknown")', ""]
    for func, struct, fields, coverage, doc in (
            ("verify", "VerifyRow", verify["report"], False,
             "Verify this library's bits: every estimator and function lane of the core's verify runs on its small "
             "fixture, and the core compares its digest with the one reference recorded for the lane (the same on "
             "every device in identical mode). With `tamper`, each lane's first input word is changed by one unit in "
             "its last place first. Only \"matched\" is a pass: an \"owed\" lane has no recorded reference yet, so it "
             "is not verified."),
            ("verify_coverage", "VerifyCoverageRow", verify["coverage"], True,
             "Which estimators and functions the verify covers: one row per estimator and function, whether it has a "
             "verify lane, a fixture, a digest and a recorded reference, and why it has no lane.")):
        out += ["", "struct %s(Copyable, Movable):" % struct, '    """One row of `%s`."""' % func]
        for name, kind in fields:
            mtype = "String" if kind == "text" or name in ("kind", "outcome") else ("Bool" if coverage else "Int64")
            out.append("    var %s: %s" % (mojo_field(name), mtype))
        out += ["", "    def __init__(out self):"]
        for name, kind in fields:
            mtype = "String" if kind == "text" or name in ("kind", "outcome") else ("Bool" if coverage else "Int64")
            out.append("        self.%s = %s" % (mojo_field(name), {"String": 'String("")', "Bool": "False", "Int64": "Int64(0)"}[mtype]))
        out += ["", ""]
        if coverage:
            out += ["def %s() raises -> List[%s]:" % (func, struct), '    """%s"""' % doc,
                    "    var handle = verify_coverage_report()"]
        else:
            out += ["def %s(tamper: Bool = False) raises -> List[%s]:" % (func, struct), '    """%s"""' % doc,
                    "    process_setup()  # the core's once-per-process setup (no C handshake in the Mojo adapter)",
                    "    var handle = verify_run_report(-1, VERIFY_TAMPER if tamper else 0)"]
        out += ["    var outcomes: List[String] = %s" % words(verify["outcomes"]),
                "    var kinds: List[String] = %s" % words(verify["kinds"]),
                "    var rows = List[%s]()" % struct,
                "    try:"]
        first = None
        for k, (name, kind) in enumerate(fields):
            reader = "_verify_texts" if kind == "text" else "_verify_ints"
            out.append("        var c%d = %s(handle, String(%s))" % (k, reader, mojo_string(name)))
            if first is None:
                first = "c%d" % k
        out += ["        for i in range(len(%s)):  # small-loop(the report's rows)" % first,
                "            var row = %s()" % struct]
        for k, (name, kind) in enumerate(fields):
            if kind == "text":
                value = "c%d[i].copy() if i < len(c%d) else String(\"\")" % (k, k)
            elif name == "outcome":
                value = "_verify_word(outcomes, c%d[i] if i < len(c%d) else Int64(-1))" % (k, k)
            elif name == "kind":
                value = "_verify_word(kinds, c%d[i] if i < len(c%d) else Int64(-1))" % (k, k)
            elif coverage:
                value = "i < len(c%d) and c%d[i] != 0" % (k, k)
            else:
                value = "c%d[i] if i < len(c%d) else Int64(0)" % (k, k)
            out.append("            row.%s = %s" % (mojo_field(name), value))
        out += ["            rows.append(row^)",
                "    except error:",
                "        result_release(handle)",
                "        raise error^",
                "    result_release(handle)",
                "    return rows^", ""]
    return "\n".join(out) + "\n"


# ---- THE NAMES THIS TEMPLATE EMITS (lane adapter-names: tools/ops/check_adapter_names.py checks them)

_DEF = re.compile(r"^    def (\w+)\((.*)\)(?: raises)?(?: -> .*)?:$")
_SELF_ARGS = {"self", "mut self", "out self", "*"}


def _split_args(text):
    """The arguments of a def line's parentheses, split at the commas outside brackets."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def _defs(lines):
    """[(def name, [argument names])] of the `    def` lines of `lines` (a method's or an accessor's text)."""
    out = []
    for line in lines:
        hit = _DEF.match(line)
        if not hit:
            continue
        args = []
        for a in _split_args(hit.group(2)):
            if a in _SELF_ARGS:
                continue
            a = re.sub(r"^(var|mut|out|ref|owned|deinit) ", "", a)
            args.append(a.split(":")[0].split("=")[0].strip())
        out.append((hit.group(1), args))
    return out


def _member_rows(scope, core, main, lines, kind):
    """The rows of one method's or accessor's text: its main name under `core`, every other def name it writes (the
    `_labels`, `_outputs`, `_count`, ... forms) under "<core> (<name>)", every argument by itself in its def's scope."""
    for name, args in _defs(lines):
        yield scope, kind, core if name == main else "%s (%s)" % (core, name), name
        for a in args:
            yield "def:%s.%s(%s)" % (scope, name, ", ".join(args)), "param", a, a


def identifiers(plans):
    """Every identifier the Mojo template writes from a manifest name (tools/ops/check_adapter_names.py): (scope,
    kind, core name, emitted) over the offer `render` uses, from the same naming functions (mojo_name, method_ident,
    fn_constant, constant_name). The structs and their methods, accessors and arguments are read off the generated def
    lines themselves, so a name that bypasses mojo_name is still checked; the runtime's fixed members (load, clone,
    digest, ...) are not rows: an overload of one by a generated method is the compiler's to judge."""
    if "words" not in plans:
        plans = plan.build_plans(plans)
    estimators, _ = mojo_offered(plans)
    module = "module:" + OUT
    for e in [x for x in estimators if x["constructs"]]:
        cls, method = e["constructs"]
        yield "struct:" + cls, "method", method, mojo_name(method, "method")
    records = {}
    for e in [x for x in estimators if not x["constructs"]]:
        sname = mojo_name(e["name"], "estimator")
        yield module, "estimator", e["name"], sname
        scope = "struct:" + e["name"]
        for _, args in _defs(init_text(e)):
            for a in args:
                yield "def:%s.__init__" % scope, "param", a, a
        attrs = {a["name"]: a for a in e["attributes"]}
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        for m in e["offered_methods"]:
            mname = method_ident(m)
            lines = method_text(dict(m, name=mname, estimator_name=e["name"]), fit_params,
                                tables=bool(e.get("text_x")))
            for row in _member_rows(scope, m["public"], mname, lines, "method"):
                yield row
            if m["sparse_output"] in ("same", "csr") and m["call_form"] != "admit":
                yield scope, "method", "%s (%s_sparse)" % (m["public"], mname), mname + "_sparse"
            if m["result_object_given"]:
                cls = mojo_name(m["result_object_class"] or "Result", "type")
                try:
                    read = record_fields([(x, ("attr", x)) for x in m["result_object_attributes"]], attrs)
                    record_struct_text(records, cls, read)
                except ValueError:
                    continue
                yield scope, "method", "%s (reader of %s)" % (m["public"], cls), mojo_name(snake(cls), "method")
        for m in e.get("named_methods", []):
            for row in _member_rows(scope, m["public"], method_ident(m), named_method_text(m), "method"):
                yield row
        for m in e.get("admit_methods", []):
            name = method_ident(m)
            for row in _member_rows(scope, m["public"], "_" + name if m["hidden"] else name, admit_method_text(m),
                                    "method"):
                yield row
        for a in e["offered_attributes"]:
            if a["compose_given"]:
                c = a["compose"]
                cls = mojo_name(c["class"] or a["name"], "type")
                try:
                    read = record_fields([(k, ("attr", v)) for k, v in c["fields"]] +
                                         [(k, ("param", v)) for k, v in c["params"]], attrs)
                    record_struct_text(records, cls, read)
                except ValueError:
                    continue
                yield scope, "attribute", a["name"], mojo_name(a["name"], "attribute")
                continue
            name = mojo_name(a["name"], "attribute")
            for row in _member_rows(scope, a["name"], name, attribute_lines(a), "attribute"):
                yield row
    for cls, (key, _) in records.items():
        yield module, "type", cls, cls
        for field, _ in key:
            yield "struct:" + cls, "field", field, field
    fmodule = "module:" + FUNCTIONS_OUT
    for f in plans["functions"]:
        if f.get("c_pending"):
            continue
        yield fmodule, "constant", f["path"], fn_constant(f["path"])
        for name in f["by_key_outputs"][:1]:
            yield fmodule, "constant", "%s (by key)" % f["path"], fn_constant(f["path"], "_BY_KEY")
        for line in function_forms_lines(f):
            hit = re.match(r"^comptime (\w+) = ", line)
            if hit:
                yield fmodule, "constant", "%s (%s)" % (f["path"], hit.group(1)), hit.group(1)
    for c in plans["constants"]:
        if mojo_constant(c) is not None:
            yield fmodule, "constant", c["full"], constant_name(c)
    if plans.get("verify"):
        for struct, fields in (("VerifyRow", plans["verify"]["report"]), ("VerifyCoverageRow",
                                                                          plans["verify"]["coverage"])):
            for name, _ in fields:
                yield "struct:" + struct, "field", name, mojo_field(name)
