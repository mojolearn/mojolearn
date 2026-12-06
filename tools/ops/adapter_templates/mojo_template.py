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

Lane SCHEMA-GEN (spec 3.2 step 5): only the estimators and methods tools/ops/adapter_templates/offer.py offers, less
what Mojo has no form for (`mojo_reason`, `method_left`), each left-out item listed in the generated file's header;
ARRAY / DICT / LIST parameters (the ARRAY note at VALUE_TYPES); QUERY methods through `Member.call` (C24); a required parameter
(C7) has no default.
"""
import json

from adapter_templates import offer

LANG = "mojo"
OUT = "mojo_api/estimators_generated.mojo"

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


def param_type(p):
    if p["value"] in NOT_OFFERED:
        return None, None
    if p["value"] in VALUE_TYPES:
        return VALUE_TYPES[p["value"]]
    if p["value"] == "tuple":
        if "length" not in p:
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
    if p.get("required") or "default_number" in p:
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


def init_text(e):
    """The constructor. Every default is a LITERAL (AGENTS.md part 6: no call as a default argument value; lane
    AUDIT-GEN): a parameter of one Mojo type takes the manifest's default as its literal; a parameter of several
    types (`Value`) or a number tuple is `Optional[...] = None`, where None means NOT GIVEN, so the core's schema
    default applies (`Value.none()` is Python's None)."""
    args = []
    body = ["        var keys = List[String]()", "        var values = List[SchemaValue]()"]
    star = False
    unset = []
    for p in e["params"]:
        mojo_type, helper = param_type(p)
        if mojo_type is None:
            continue
        if p["keyword_only"] and not star:
            args.append("*")
            star = True
        if mojo_type in (ARRAY, LIST):
            # required (C7): no default, always given; else Optional, None: not given (the core's default)
            if p.get("required"):
                if args and not star:
                    args.append("*")   # a required argument after defaulted ones: Mojo takes it by name only
                    star = True
                args.append("%s: List[Float64]" % p["name"])
                if mojo_type == ARRAY:
                    args.append("%s_cols: Int" % p["name"])
                body.append("        keys.append(String(%s))" % json.dumps(p["name"]))
                body.append("        values.append(%s(%s%s))" % (helper, p["name"],
                                                                 (", %s_cols" % p["name"]) if mojo_type == ARRAY else ""))
                continue
            args.append("%s: Optional[List[Float64]] = None" % p["name"])
            if mojo_type == ARRAY:
                args.append("%s_cols: Int = 0" % p["name"])
            unset.append((p["name"], p["default"], False))
            body.append("        if %s:" % p["name"])
            body.append("            keys.append(String(%s))" % json.dumps(p["name"]))
            body.append("            values.append(%s(%s.value()%s))" % (
                helper, p["name"], (", %s_cols" % p["name"]) if mojo_type == ARRAY else ""))
            continue
        if mojo_type == DICT:
            args.append("%s_keys: Optional[List[String]] = None" % p["name"])
            args.append("%s_values: Optional[List[Float64]] = None" % p["name"])
            unset.append((p["name"], p["default"], False))
            body.append("        if %s_keys and %s_values:" % (p["name"], p["name"]))
            body.append("            keys.append(String(%s))" % json.dumps(p["name"]))
            body.append("            values.append(named_dict(%s_keys.value(), %s_values.value()))" % (
                p["name"], p["name"]))
            continue
        if mojo_type != MULTI and not mojo_type.startswith(TUPLE_PREFIX) and not literal_fits(p, mojo_type):
            mojo_type = MULTI   # a default the one Mojo type cannot hold (a spelling, a list): not given = default
        if mojo_type == MULTI or mojo_type.startswith(TUPLE_PREFIX):
            args.append("%s: Optional[%s] = None" % (p["name"], mojo_type))
            unset.append((p["name"], p["default"], mojo_type == MULTI))
            body.append("        if %s:" % p["name"])
            body.append("            keys.append(String(%s))" % json.dumps(p["name"]))
            if mojo_type == MULTI:
                body.append("            values.append(%s.value().named())" % p["name"])
            else:
                count = int(mojo_type[len(TUPLE_PREFIX):].count("Float64"))
                body.append("            var numbers: List[Float64] = [%s]" % ", ".join(
                    "%s.value()[%d]" % (p["name"], k) for k in range(count)))
                body.append("            values.append(named_numbers(numbers))")
            continue
        args.append("%s: %s = %s" % (p["name"], mojo_type, mojo_literal(p["default"], mojo_type)))
        body.append("        keys.append(String(%s))" % json.dumps(p["name"]))
        body.append("        values.append(%s(%s))" % (helper, p["name"]))
    body.append("        self.member = Member(String(%s), keys^, values^)" % json.dumps(e["name"]))
    doc = "%s (the Python class's parameters, names, order and defaults" % e["doc"].rstrip(".")
    if unset:
        shown = ", ".join("%s=%s" % (name, ("(%s)" % ", ".join(repr(v) for v in default))
                                     if isinstance(default, list) else repr(default))
                          for name, default, _ in unset)
        doc += "; a parameter left None takes the core's default: %s" % shown
        if any(multi for _, _, multi in unset):
            doc += "; `Value.none()` is Python's None"
    return ["    def __init__(out self, %s) raises:" % ", ".join(args), '        """%s)."""' % doc] + body


def keyword_offered(q):
    """A keyword parameter a Mojo method offers: one plain scalar type (`Optional[T] = None`: not given)."""
    mojo_type, _ = param_type(q)
    return mojo_type in ("Bool", "Int", "Float64", "String")


def keyword_args(m, fit_params):
    """The fit keywords as keyword-only arguments (`Optional[T] = None`: not given) and the body lines that turn
    the given ones into named values (`fit_keys`, `fit_values`)."""
    args = []
    body = ["        var fit_keys = List[String]()", "        var fit_values = List[SchemaValue]()"]
    for q in fit_params:
        if not keyword_offered(q):
            continue   # listed in the file's header (`keyword_left`): the core's default holds
        mojo_type, helper = param_type(q)
        args.append("%s: Optional[%s] = None" % (q["name"], mojo_type))
        body.append("        if %s:" % q["name"])
        body.append("            fit_keys.append(String(%s))" % json.dumps(q["name"]))
        body.append("            fit_values.append(%s(%s.value()))" % (helper, q["name"]))
    return args, body


def data_args(m, weighted, labels=False):
    """The method's data arguments and the views they make (X, y, sample_weight, classes, targets). `weighted`:
    the overload that takes sample_weight (no default: a `List[Float32]()` default would be a call as a default
    argument value, AGENTS.md part 6; the overload without it passes no weights)."""
    names = {i["name"]: i for i in m["inputs"]}
    args = ["x: List[Float32]"]
    y_view = "MemberMatrix()"
    classes = "0"
    tail = []
    if "y" in names:
        y = names["y"]
        if y["class_codes"] and labels:
            args.append("y: List[Float64]")
            y_view = 'labels_matrix(y, rows, "y")'
            classes = "MEMBER_CLASSES_LABELS"
        elif y["class_codes"]:
            args.append("y: List[Int32]")
            y_view = 'i32_matrix(y, rows, "y")'
        else:
            args.append("y: List[Float32]")
            y_view = 'f32_matrix(y, rows, targets, "y")' if y["shape"].endswith(",t]") else 'f32_matrix(y, rows, 1, "y")'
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


def out_cols(shape):
    """The training output's width of a fit method, or None when the shape cannot be sized before the fit."""
    inner = shape.strip("[]").split(",")
    if len(inner) == 1:
        return "1"
    if inner[1] == "d":
        return "cols"
    return None


def mojo_reason(m):
    """Why the Mojo adapter does not offer an otherwise offered method (offer.method_reason), or None."""
    form = m["output"]["form"]
    if form == "rows" and m["output"]["dtype"] not in ELEMENTS:
        return "an output of dtype %s has no Mojo form here" % m["output"]["dtype"]
    if m["op"] == "FIT" and m["fit_output"] is not None and out_cols(m["output"]["shape"]) is None:
        return "a training output of shape %s cannot be sized before the fit" % m["output"]["shape"]
    if form == "scalar" and m.get("query") is not None:
        return "a scalar query: no Member call for it"
    return None


def method_left(e, m, fit_params):
    """What of an offered method the Mojo adapter leaves out (header lines): non-fit keyword params (the core's
    defaults hold: Member has no call keywords), fit keywords of a type with no Mojo form, and fit keywords on a
    fit output method (Member.fit_output takes none)."""
    left = []
    if m["op"] != "FIT" and m.get("params"):
        left.append((e["name"], m["name"], "its keywords %s are not offered (the core's defaults hold)" % ", ".join(
            q["name"] for q in m["params"])))
    if m["op"] == "FIT" and m["fit_output"] is not None and fit_params:
        left.append((e["name"], m["name"], "the fit keywords are not offered on it (Member.fit_output takes none)"))
    if m["name"] == "fit":
        skipped = [q["name"] for q in fit_params if not keyword_offered(q)]
        if skipped:
            left.append((e["name"], m["name"], "the fit keywords %s have no Mojo form here" % ", ".join(skipped)))
    return left


def method_text(m, fit_params):
    """One method; a method taking sample_weight is two overloads (with and without it); a method whose y may be
    numeric labels has both again with `y: List[Float64]` (the core encodes them), and a predict of class codes a
    `predict_labels` beside it; a fit form takes the fit method's keywords."""
    takes_weights = any(i["name"] == "sample_weight" for i in m["inputs"])
    takes_labels = any(i["name"] == "y" and i.get("labels") for i in m["inputs"])
    out = []
    for labels in ([False, True] if takes_labels else [False]):
        for weighted in ([False, True] if takes_weights else [False]):
            if out:
                out.append("")
            out += _method_variant(m, weighted, labels,
                                   fit_params if m["op"] == "FIT" and m["fit_output"] is None else [])
    if m["output"]["role"] == "class_codes" and m["op"] == "PREDICT":
        out += ["", "    def %s_labels(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:" % m["name"],
                '        """`%s` of a fit on numeric labels: the labels themselves (the core maps the codes back)."""'
                % m["name"],
                "        return apply_float64(self.member, MEMBER_OP_%s, x, rows, cols)" % m["op"]]
    return out


def _method_variant(m, weighted, labels, fit_params):
    args, y_view, w_view, classes = data_args(m, weighted, labels)
    kw_args, kw_body = keyword_args(m, fit_params) if fit_params else ([], [])
    if kw_args:
        args = args + ["*"] + kw_args
    op = "MEMBER_OP_" + m["op"]
    x_view = 'f32_matrix(x, rows, cols, "X")'
    form = m["output"]["form"]
    elem, elem_dtype, zero = ELEMENTS.get(m["output"]["dtype"] or "", (None, None, None))
    doc ='        """`%s`: %s -> %s."""' % (m["name"], ", ".join(
        i["name"] for i in m["inputs"] if weighted or i["name"] != "sample_weight"),
                                             "self" if form == "self" else (m["output"]["dtype"] + (
                                                 m["output"]["shape"] or "")))
    if m["op"] == "FIT" and m["fit_output"] is None:
        if kw_args:
            return (["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc] + kw_body +
                    ["        self.member.fit(%s, %s, %s, %s, fit_keys, fit_values)" % (x_view, y_view, w_view, classes)])
        return ["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc,
                "        self.member.fit(%s, %s, %s, %s)" % (x_view, y_view, w_view, classes)]
    if m["op"] == "FIT":
        return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], ", ".join(args), elem), doc,
                "        var out = List[%s](length=rows * %s, fill=%s)" % (elem, out_cols(m["output"]["shape"]), zero),
                "        self.member.fit_output(%s, %s, %s, %s, MEMBER_OP_%s, out_matrix(out, rows, %s, %s))" % (
                    x_view, y_view, w_view, classes, m["fit_output"], out_cols(m["output"]["shape"]), elem_dtype),
                "        return out^"]
    if form == "self":
        return ["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc,
                "        self.member.update(%s, %s, %s, %s, %s)" % (op, x_view, y_view, w_view, classes)]
    if form == "scalar":
        return ["    def %s(mut self, %s) raises -> Float64:" % (m["name"], ", ".join(args)), doc,
                "        return self.member.score(%s, %s, %s, %s)" % (op, x_view, y_view, w_view)]
    if m.get("query") is not None:
        # a QUERY method (C24): the base operation with the method's query word (Member.call), its width from the
        # core's OUTPUTS of that operation
        return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[%s]:" % (m["name"], elem),
                doc,
                '        var view = f32_matrix(x, rows, cols, "X")',
                "        var width = self.member.outputs(%s, cols, 1)[0]" % op,
                "        var out = List[%s](length=rows * width, fill=%s)" % (elem, zero),
                "        _ = self.member.call(%s, view, out_matrix(out, rows, width, %s), %d)" % (
                    op, elem_dtype, m["query"]),
                "        return out^"]
    if m["output"]["dtype"] == "I32":
        return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:" % m["name"], doc,
                "        return apply_int32(self.member, %s, x, rows, cols)" % op]
    return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[%s]:" % (m["name"], elem), doc,
            "        return apply_%s(self.member, %s, x, rows, cols)" % (elem.lower(), op)]


def attribute_text(a):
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


def mojo_offered(manifest):
    """offer.offered, less the methods Mojo has no form for (mojo_reason), plus the parts of offered methods and
    the attributes it leaves out: (estimators, left)."""
    estimators, left = offer.offered(manifest)
    for e in estimators:
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        keep = []
        for m in e["offered_methods"]:
            why = mojo_reason(m)
            if why:
                left.append((e["name"], m["name"], why))
                continue
            left += method_left(e, m, fit_params)
            keep.append(m)
        e["offered_methods"] = keep
        attrs = []
        for a in e["attributes"]:
            if a.get("c_pending"):
                left.append((e["name"], a["name"], "C path: %s" % a["c_pending"]))
            elif a["dtype"] == "text":
                left.append((e["name"], a["name"], "a text attribute: no Member accessor for it"))
            elif a.get("list"):
                # pass 3 (spec 2.6): item by item through mojolearn_estimator_attribute_item (ABI 9, lane W1)
                left.append((e["name"], a["name"], "a list attribute: no Member accessor for it yet"))
            else:
                attrs.append(a)
        e["offered_attributes"] = attrs
    return estimators, left


def op_names(estimators):
    """The MEMBER_OP_* names the generated structs use (imported by name; FIT always)."""
    ops = {"FIT"}
    for e in estimators:
        for m in e["offered_methods"]:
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


FUNCTIONS_OUT = "mojo_api/functions_generated.mojo"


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
    return (c["module"].replace(".", "_").upper() + "_" if c["module"] else "") + c["name"].upper()


def functions_text(manifest):
    """mojo_api/functions_generated.mojo (pass 3, C_LIBRARY_PASS3_SPEC.md 4.5 and 5.5): each public function's path
    (the name mojolearn_function_find takes, found once) and each public constant a comptime can hold. The calls
    themselves go through the runtime's function call (lane A-MOJO, wave 3: mojo_api has no function call yet), so
    no wrapper is generated here; a constant that is a table is listed as not offered."""
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE MOJO ADAPTER\'S FUNCTIONS AND CONSTANTS, GENERATED (lane R2 GEN-3): the public path of each function',
           "of the core (FN_<MODULE>_<NAME>, for mojolearn_function_find) and each public constant a comptime holds",
           "(<MODULE>_<NAME>). Regenerate with python3 tools/ops/gen_member_schema.py && python3",
           "tools/ops/gen_adapters.py --lang mojo.", ""]
    left = []
    for f in manifest.get("functions", []):
        if f.get("c_pending"):
            left.append("'%s': not served by the C library yet: %s" % (f["path"], f["c_pending"]))
    for c in manifest.get("constants", []):
        if mojo_constant(c) is None:
            left.append("%s.%s: a table (tuple / dict) has no comptime form here" % (c["module"], c["name"]))
    if left:
        out.append("NOT OFFERED IN THIS PASS:")
        out += ["  " + x.replace('"""', "'''") for x in left]
    out += ['"""', ""]
    for f in manifest.get("functions", []):
        if not f.get("c_pending"):
            out.append("#: %s" % f["doc"].replace("\n", " "))
            out.append("comptime FN_%s = %s" % (f["path"].replace(".", "_").upper(), json.dumps(f["path"])))
    for c in manifest.get("constants", []):
        held = mojo_constant(c)
        if held is not None:
            out.append("#: %s" % c["doc"].replace("\n", " "))
            out.append("comptime %s: %s = %s" % (constant_name(c), held[0], held[1]))
    return "\n".join(out) + "\n"


def render(manifest, conformance, function_conformance=None):
    # `function_conformance` (lane P3-W1B): capi/tests/function_conformance.json, handed over by gen_adapters.py; the
    # Mojo function replay is lane A-MOJO's (spec 7.3), so nothing is written from it yet
    _ = function_conformance
    estimators, left = mojo_offered(manifest)
    left += construct_left(estimators, conformance)
    ops = op_names(estimators)
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/mojolearn_api.json; do not edit.",
           '"""THE MOJO ADAPTER\'S ESTIMATORS, GENERATED (lane ADAPTER-GEN): one struct per schema estimator over the',
           "runtime's `Member` (mojo_api/member.mojo), made BY NAME from the core schema (its defaults, checks, refusal",
           "texts and stages, as the C API), with the Python class's parameter names, order and defaults; one method per",
           "schema method; one typed accessor per fitted attribute (read by name). Data: row-major `List[Float32]` with",
           "its (rows, cols); class codes `List[Int32]` (0 .. classes-1) with their class count. Regenerate with",
           "python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang mojo.",
           "",
           "One public call is one member operation (serial by nature; the member's RUN is parallel inside).",
           ""]
    out += [line.replace('"""', "'''") for line in offer.header_lines(left, "")]
    out += ['"""',
           "from std.collections import Optional",
           "from core.member_abi import (",
           "    MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32,",
           "    %s," % ", ".join("MEMBER_OP_" + op for op in ops),
           ")",
           "from core.member_schema_types import SchemaValue",
           "from core.member_labels import MEMBER_CLASSES_LABELS",
           "from mojo_api.member import (",
           "    Member, Value, f32_matrix, i32_matrix, labels_matrix, weights_matrix, out_matrix, apply_float32,",
           "    apply_int32, apply_float64,",
           "    named_bool, named_int, named_float, named_text, named_opt_int, named_opt_float, named_opt_text,",
           "    named_numbers, named_array, named_dict,",
           ")",
           "",
           "#: The schema these structs were generated from (mojolearn_core_schema_hash of the core built with them).",
           "comptime MOJO_API_SCHEMA_HASH = %d" % manifest["schema_hash"]]
    for e in estimators:
        out += ["", "", "struct %s(Movable):" % e["name"],
                '    """%s"""' % e["doc"].rstrip("."),
                "", "    var member: Member", ""]
        out += init_text(e)
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        for m in e["offered_methods"]:
            out.append("")
            out += method_text(m, fit_params)
        for a in e["offered_attributes"]:
            out.append("")
            out += attribute_text(a)
        # ABI 7 (lane CAPI-DEVICES): the identity digest, and the columns and modes the family has kernels for
        out += ["", "    def digest(self) raises -> String:",
                '        """The fitted digest (64 lowercase hex digits; core/fitted_digest.mojo): the same fit gives the '
                'same digest on every column."""',
                "        return self.member.digest()",
                "", "    @staticmethod", "    def devices() -> List[String]:",
                '        """The devices this estimator\'s family has kernels for (the manifest\'s); a binary runs one '
                'column: the CPU with -D MOJOLEARN_COLUMN_CPU, else its accelerator target\'s GPU."""',
                "        var names: List[String] = [%s]" % ", ".join(json.dumps(d) for d in e["devices"]),
                "        return names^",
                "", "    @staticmethod", "    def modes() -> List[String]:",
                '        """The numeric modes its family has kernels for (the manifest\'s); a binary runs its compiled '
                'mode."""',
                "        var names: List[String] = [%s]" % ", ".join(json.dumps(m) for m in e["modes"]),
                "        return names^"]
    return {OUT: "\n".join(out) + "\n", FUNCTIONS_OUT: functions_text(manifest)}
