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
        if y["class_codes"] and labels == TEXT:
            args.append("y: List[String]")
            y_view = "y"
            classes = "MEMBER_CLASSES_LABELS"
        elif y["class_codes"] and labels:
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


def targets_word(m):
    """The y columns of a method's coming call for the core's sizing (`Member.outputs`): the `targets` argument of a
    "[n,t]" y, 1 for another y, 0 without one."""
    for i in m["inputs"]:
        if i["name"] == "y":
            return "targets" if i["shape"].endswith(",t]") else "1"
    return "0"


def mojo_reason(m):
    """Why the Mojo adapter does not offer an otherwise offered method (offer.method_reason), or None. A fit output of
    any shape is offered (lane A2-R): the core sizes it, asked of the unfitted state (`Member.outputs`, the two-call
    protocol), and a member that cannot size it before the fit refuses in its own words."""
    form = m["output"]["form"]
    if form == "rows" and m["output"]["dtype"] not in ELEMENTS:
        return "an output of dtype %s has no Mojo form here" % m["output"]["dtype"]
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
    # TEXT labels (lane A2-R, ABI 9 amended): a fit (no fit output) and a score take them; a partial fit takes class
    # codes only (capi/mojolearn_core.h THE LABELS RULE) and a fit output of a text fit has no Member form
    text_form = takes_labels and ((m["op"] == "FIT" and m["fit_output"] is None) or m["output"]["form"] == "scalar")
    out = []
    for labels in ([False, True] + ([TEXT] if text_form else []) if takes_labels else [False]):
        for weighted in ([False, True] if takes_weights else [False]):
            if out:
                out.append("")
            out += _method_variant(m, weighted, labels,
                                   fit_params if m["op"] == "FIT" and m["fit_output"] is None else [])
    if m["output"]["role"] == "class_codes" and m["op"] == "PREDICT":
        out += ["", "    def %s_labels(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:" % m["name"],
                '        """`%s` of a fit on numeric labels: the labels themselves (the core maps the codes back)."""'
                % m["name"],
                "        return apply_float64(self.member, MEMBER_OP_%s, x, rows, cols)" % m["op"],
                "", "    def %s_text(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[String]:" % m["name"],
                '        """`%s` of a fit on TEXT labels: the core writes each row\'s class index, mapped through '
                'classes_ (read once after the fit)."""' % m["name"],
                '        return self.member.predict_text(MEMBER_OP_%s, f32_matrix(x, rows, cols, "X"))' % m["op"]]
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
                "        var out = List[%s](length=size[0] * size[1], fill=%s)" % (elem, zero),
                "        self.member.fit_output(%s, %s, %s, %s, MEMBER_OP_%s, out_matrix(out, size[0], size[1], %s))" % (
                    x_view, y_view, w_view, classes, m["fit_output"], elem_dtype),
                "        return out^"]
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
    if m["output"]["dtype"] == "I32":
        return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:" % m["name"], doc,
                "        return apply_int32(self.member, %s, x, rows, cols)" % op]
    return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[%s]:" % (m["name"], elem), doc,
            "        return apply_%s(self.member, %s, x, rows, cols)" % (elem.lower(), op)]


def attribute_text(a):
    # ABI 10 (lane A3-R): a handle-valued attribute (decision (d)) is a NEW fitted Member the caller owns (item -1: the
    # attribute itself; a list's item i); a list attribute item by item; a setting-shaped one has its shape beside it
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
    return _attribute_plain(a)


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
#: items (the RESULT of __iter__), __getitem__(ind)
MOJO_PROTOCOL = {"len": "__len__", "iter": "items", "getitem": "__getitem__"}


def named_reason(m):
    """ABI 10 (lane A3-R): why a method offer.py leaves out is not served through `Member.call_named` either, or None.
    Served: a method whose outputs are a RESULT (get_feature_names_out's names, a splitter's split / get_n_splits, a
    tree's leaf counts) or one number (a method without X: get_depth, __len__), taking X (or no X) and keywords of a
    plain type. Its outputs come back as `NamedOutputs` (fields by name) or the number."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    form = m["output"]["form"]
    if form not in ("result", "scalar"):
        return "outputs of form %s through call_named: no Mojo form here yet" % form
    names = [i["name"] for i in m["inputs"]]
    other = [n for n in names if n != "X"]
    if other:
        return "takes %s: the Mojo call_named wrapper passes X only" % ", ".join(other)
    if m["op"] == "FIT":
        return "a fit through call_named (Member.fit_result): no generated wrapper yet"
    x = next((i for i in m["inputs"] if i["name"] == "X"), None)
    if x is not None and x["shape"] and x["shape"].count(",") != 1:
        return "takes X of shape %s" % x["shape"]
    return None   # (keywords of no plain Mojo type are left to the core's default: a header line, mojo_offered)


def op_word(m):
    """The operation word of a method in Mojo: MEMBER_OP_<op>, or the schema's SCHEMA_OP_NAMES (64) for the names op
    (get_feature_names_out: answered by the core, no member operation)."""
    return "SCHEMA_OP_NAMES" if m["op"] == "NAMES" else "MEMBER_OP_" + m["op"]


def named_method_text(m):
    """A method served through `Member.call_named` (`named_reason`): X when it takes one, its plain keywords
    (`Optional[T] = None`: not given), the query word; a RESULT method answers `NamedOutputs`, a scalar one Float64
    (`__len__`: Int). __getitem__ takes its index positionally (Python's protocol)."""
    name = MOJO_PROTOCOL.get(m.get("protocol"), m["name"])
    takes_x = any(i["name"] == "X" for i in m["inputs"])
    args = ["x: List[Float32]", "rows: Int", "cols: Int"] if takes_x else []
    body = ["        var keys = List[String]()", "        var values = List[SchemaValue]()"]
    if m.get("protocol") == "getitem":
        first = m["params"][0]["name"] if m.get("params") else "ind"
        args.append("%s: Int" % first)
        body += ["        keys.append(String(%s))" % json.dumps(first), "        values.append(named_int(%s))" % first]
    else:
        kw = []
        for q in m.get("params", []):
            if not keyword_offered(q):
                continue   # the core's default holds (a header line: mojo_offered)
            mojo_type, helper = param_type(q)
            kw.append("%s: Optional[%s] = None" % (q["name"], mojo_type))
            body += ["        if %s:" % q["name"], "            keys.append(String(%s))" % json.dumps(q["name"]),
                     "            values.append(%s(%s.value()))" % (helper, q["name"])]
        if kw:
            args += ["*"] + kw
    x_view = 'f32_matrix(x, rows, cols, "X")' if takes_x else "MemberMatrix()"
    call = ("self.member.call_named(%s, %d, %s, MemberMatrix(), MemberMatrix(), keys, values, MemberMatrix(), "
            "MemberMatrix())" % (op_word(m), m["query"] if m.get("query") is not None else -1, x_view))
    doc = '        """`%s` (the Python method %s) through the core\'s call_named: %s."""' % (
        name, m["name"], "its RESULT's fields by name" if m["output"]["form"] == "result" else "its number")
    if m["output"]["form"] == "result":
        return ["    def %s(mut self%s) raises -> NamedOutputs:" % (name, "".join(", " + a for a in args)), doc] + body + [
            "        return %s" % call]
    ret = "Int" if m.get("protocol") == "len" else "Float64"
    return ["    def %s(mut self%s) raises -> %s:" % (name, "".join(", " + a for a in args), ret), doc] + body + [
        "        return %s(%s.value)" % (ret, call)]


def mojo_offered(manifest):
    """offer.offered, less the methods Mojo has no form for (mojo_reason), plus the parts of offered methods and
    the attributes it leaves out: (estimators, left). ABI 10 (lane A3-R): a method offer.py leaves out that
    `Member.call_named` serves (`named_reason`: RESULT outputs, one number, no X, keywords) is offered as a
    `named_methods` entry; list, setting-shaped and handle-valued attributes have their accessors."""
    estimators, left = offer.offered(manifest)
    offered_names = {e["name"] for e in estimators}
    still_left = []
    for est, method, reason in left:
        e = next((x for x in estimators if x["name"] == est), None) if method and est in offered_names else None
        m = next((x for x in e["methods"] if x["name"] == method), None) if e is not None else None
        if m is not None and named_reason(m) is None:
            e.setdefault("named_methods", []).append(m)
            skipped = [q["name"] for q in m.get("params", []) if not keyword_offered(q)]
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
            why = mojo_reason(m)
            if why:
                left.append((e["name"], m["name"], why))
                continue
            left += method_left(e, m, fit_params)
            keep.append(m)
        e["offered_methods"] = keep
        e.setdefault("named_methods", [])
        attrs = []
        for a in e["attributes"]:
            if a.get("c_pending"):
                left.append((e["name"], a["name"], "C path: %s" % a["c_pending"]))
            elif a["dtype"] == "text":
                left.append((e["name"], a["name"], "a text attribute: no Member accessor for it"))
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
        for m in e["offered_methods"] + e.get("named_methods", []):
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


# ---- THE FUNCTION CONFORMANCE REPLAY (lane A2-R): mojo_api/function_conformance_generated.mojo from
# capi/tests/function_conformance.json (its cases INLINE, lane P3-W1B), called by mojo_api/tests/mojo_api_smoke.mojo
# through the runtime's function call (mojo_api/functions.mojo). One Mojo function per public function (its cases in
# straight-line code: the values, the arrays as typed list literals, the expectations), so no case data is parsed at
# run time.

FUNCTION_CASES_OUT = "mojo_api/function_conformance_generated.mojo"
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


def mojo_value(v):
    """A case's named value as the named-value helper of mojo_api/member.mojo the core reads as the same kind."""
    kind = v.get("kind")
    # lane FIX-TEMPLATES: each kind's own field read AS that kind (offer.py `stated_value`); a value that does not read
    # as its kind (or a kind with no named-value helper: was read as numbers) raises ValueError, which
    # function_cases_text turns into a LEFT line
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
        raw, why = offer.stated_value(kind, raw)
        if why:
            raise ValueError("the value %s: %s" % (v.get("key"), why))
        if kind == "int":
            return "named_int(%d)" % raw
        if kind == "float":
            return "named_float(%s)" % mojo_number(raw, "DType.float64")
        if kind == "bool":
            return "named_bool(%s)" % ("True" if raw else "False")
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
        elem, maker, dword = MOJO_ARRAY[a["dtype"]]
        name = "a_%s_%d" % (tag, j)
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
    out.append("    var out_%s = function_call(fid, keys_%s, values_%s, akeys_%s, arrays_%s)" % (
        tag, tag, tag, tag, tag))
    for j, x in enumerate(c.get("expect", [])):
        want = "want_%s_%d" % (tag, j)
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


def function_cases_text(function_conformance, manifest):
    """mojo_api/function_conformance_generated.mojo: `run_function_conformance()` replays every function's unknown
    keyword, stated refusal and inline cases (each refused with its exact text, or each expected output within its
    tolerance, 0 the same bits, and the same call twice the same bits), and prints each skip with its reason."""
    doc = function_conformance or {"schema_hash": manifest["schema_hash"], "functions": []}
    paths = {f["path"] for f in manifest.get("functions", []) if not f.get("c_pending")}
    by_path = {f["path"]: f for f in manifest.get("functions", [])}
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_adapters.py --lang mojo from capi/tests/function_conformance.json; do not edit.",
           '"""THE PUBLIC FUNCTIONS\' CONFORMANCE CASES, REPLAYED FROM MOJO (lane A2-R): one function per public function',
           "of capi/tests/function_conformance.json, its inline cases as straight-line calls through mojo_api/functions.mojo;",
           "`run_function_conformance()` (mojo_api/tests/mojo_api_smoke.mojo calls it) raises at the first difference.",
           '"""',
           "from std.math import inf, nan",
           "from core.member_schema_types import SchemaValue",
           "from mojo_api.member import named_int, named_float, named_bool, named_text, named_none, named_numbers",
           "from mojo_api.functions import FunctionArray, FunctionOutputs, function_id, function_call",
           "",
           "#: The schema the cases were generated from (the manifest's; mojolearn_core_schema_hash of the core).",
           "comptime FUNCTION_CONFORMANCE_SCHEMA_HASH = %d" % int(doc.get("schema_hash", manifest["schema_hash"])),
           "",
           "",
           "def _numbers(values: List[Float64]) -> List[Float64]:",
           "    return values.copy()",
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
                stated, why = offer.stated_case_value(r["param"], r["kind"], r.get("value"))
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
           "from core.member_schema_types import SchemaValue, SCHEMA_OP_NAMES",
           "from core.member_used import member_used_mode_name, member_used_vendor_name",
           "from core.member_labels import MEMBER_CLASSES_LABELS",
           "from mojo_api.member import (",
           "    Member, Value, f32_matrix, i32_matrix, labels_matrix, weights_matrix, out_matrix, apply_float32,",
           "    apply_int32, apply_float64, query_float32, query_float64, query_int32,",
           "    named_bool, named_int, named_float, named_text, named_opt_int, named_opt_float, named_opt_text,",
           "    named_numbers, named_array, named_dict, NamedOutputs,",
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
        for m in e.get("named_methods", []):
            out.append("")
            out += named_method_text(m)
        for a in e["offered_attributes"]:
            out.append("")
            out += attribute_text(a)
        if any(i["name"] == "y" and i.get("labels") for m in e["offered_methods"] for i in m["inputs"]):
            # TEXT labels (lane A2-R): the classes_ of a fit on text labels, read once after that fit, in the core's
            # order (Python's sort of str: by code point)
            out += ["", "    def classes_text(self) -> List[String]:",
                    '        """classes_ of a fit on TEXT labels (empty after any other fit): the labels sorted by '
                    'code point, as Python sorts str."""',
                    "        return self.member.classes_text.copy()"]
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
                "        return member_used_vendor_name(self.member.used()[1])",
                "", "    def save(self) raises -> List[UInt8]:",
                '        """The model file\'s bytes (the Python package\'s format); Member.load reads them back."""',
                "        return self.member.save()",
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
    return {OUT: "\n".join(out) + "\n", FUNCTIONS_OUT: functions_text(manifest),
            FUNCTION_CASES_OUT: function_cases_text(function_conformance, manifest)}
