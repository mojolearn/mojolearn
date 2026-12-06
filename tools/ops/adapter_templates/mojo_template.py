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
"""
import json

LANG = "mojo"
OUT = "mojo_api/estimators_generated.mojo"

# manifest value type -> (Mojo type, named-value helper of mojo_api/member.mojo)
VALUE_TYPES = {
    "bool": ("Bool", "named_bool"),
    "int": ("Int", "named_int"),
    "float": ("Float64", "named_float"),
    "str": ("String", "named_text"),
    "str|array": ("String", "named_text"),     # the array form is refused on the C / Mojo path (explicit centers)
    "int|None": ("Optional[Int]", "named_opt_int"),
    "float|None": ("Optional[Float64]", "named_opt_float"),
    "str|None": ("Optional[String]", "named_opt_text"),
    "str|dict|None": ("Optional[String]", "named_opt_text"),  # a dict is a Python object: not offered
}
NOT_OFFERED = {"None", "array|None"}            # only None (the default) is accepted: the core's default holds
MULTI = "Value"                                 # any other union: mojo_api/member.mojo Value
TUPLE_PREFIX = "Tuple["                         # a fixed-length number tuple ("tuple" with its "length")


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
        return TUPLE_PREFIX + ", ".join(["Float64"] * p["length"]) + "]", None
    return MULTI, None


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


def keyword_args(m, fit_params):
    """The fit keywords as keyword-only arguments (`Optional[T] = None`: not given) and the body lines that turn
    the given ones into named values (`fit_keys`, `fit_values`)."""
    args = []
    body = ["        var fit_keys = List[String]()", "        var fit_values = List[SchemaValue]()"]
    for q in fit_params:
        mojo_type, helper = param_type(q)
        if mojo_type is None or mojo_type == MULTI or mojo_type.startswith(TUPLE_PREFIX) or mojo_type.startswith("Optional["):
            raise ValueError("fit keyword %s: value type %s has no Mojo form here" % (q["name"], q["value"]))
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
    inner = shape.strip("[]").split(",")
    if len(inner) == 1:
        return "1"
    if inner[1] == "d":
        return "cols"
    raise ValueError("a fit output of shape %s cannot be sized before the fit" % shape)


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
            out += _method_variant(m, weighted, labels, fit_params if m["op"] == "FIT" else [])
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
    elem = {"F32": "Float32", "I32": "Int32"}.get(m["output"]["dtype"] or "", None)
    doc = '        """`%s`: %s -> %s."""' % (m["name"], ", ".join(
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
        if kw_args:
            raise ValueError("%s: fit keywords on a fit output method: not generated yet" % m["name"])
        return ["    def %s(mut self, %s) raises -> List[%s]:" % (m["name"], ", ".join(args), elem), doc,
                "        var out = List[%s](length=rows * %s, fill=%s)" % (elem, out_cols(m["output"]["shape"]),
                                                                       "0.0" if elem == "Float32" else "0"),
                "        self.member.fit_output(%s, %s, %s, %s, MEMBER_OP_%s, out_matrix(out, rows, %s, %s))" % (
                    x_view, y_view, w_view, classes, m["fit_output"], out_cols(m["output"]["shape"]),
                    "MEMBER_" + m["output"]["dtype"]),
                "        return out^"]
    if form == "self":
        return ["    def %s(mut self, %s) raises:" % (m["name"], ", ".join(args)), doc,
                "        self.member.update(%s, %s, %s, %s, %s)" % (op, x_view, y_view, w_view, classes)]
    if form == "scalar":
        return ["    def %s(mut self, %s) raises -> Float64:" % (m["name"], ", ".join(args)), doc,
                "        return self.member.score(%s, %s, %s)" % (op, x_view, y_view)]
    return ["    def %s(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[%s]:" % (m["name"], elem), doc,
            "        return apply_%s(self.member, %s, x, rows, cols)" % (elem.lower(), op)]


def attribute_text(a):
    if a["dtype"] == "labels":
        # the classes of a fit on numeric labels, float64 or int64 as stored: read as float64 values
        return ["    def %s(self) raises -> List[Float64]:" % a["name"],
                '        """%s (shape %s, the labels\' dtype; as float64)."""' % (a["doc"].rstrip("."), a["shape"]),
                "        return self.member.attribute_as_f64(String(%s))" % json.dumps(a["name"])]
    if a["rank"] == 0 and a["dtype"] in ("I64", "I32"):
        ret, call = "Int", "attribute_int"
    elif a["rank"] == 0:
        ret, call = "Float64", "attribute_float"
    elif a["dtype"] == "F32":
        ret, call = "List[Float32]", "attribute_f32"
    else:
        ret, call = "List[Float64]", "attribute_f64"
    return ["    def %s(self) raises -> %s:" % (a["name"], ret),
            '        """%s (shape %s, %s)."""' % (a["doc"].rstrip("."), a["shape"], a["dtype"]),
            "        return self.member.%s(String(%s))" % (call, json.dumps(a["name"]))]


def render(manifest, conformance):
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
           '"""',
           "from std.collections import Optional",
           "from core.member_abi import (",
           "    MemberMatrix, MEMBER_F32, MEMBER_I32,",
           "    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_TRANSFORM,",
           "    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_DECISION, MEMBER_OP_PREDICT_STD,",
           "    MEMBER_OP_SCORE_SAMPLES,",
           ")",
           "from core.member_schema_types import SchemaValue",
           "from core.member_labels import MEMBER_CLASSES_LABELS",
           "from mojo_api.member import (",
           "    Member, Value, f32_matrix, i32_matrix, labels_matrix, weights_matrix, out_matrix, apply_float32,",
           "    apply_int32, apply_float64,",
           "    named_bool, named_int, named_float, named_text, named_opt_int, named_opt_float, named_opt_text,"
           + (" named_numbers," if any(p["value"] == "tuple" for e in manifest["estimators"] for p in e["params"]) else ""),
           ")",
           "",
           "#: The schema these structs were generated from (mojolearn_core_schema_hash of the core built with them).",
           "comptime MOJO_API_SCHEMA_HASH = %d" % manifest["schema_hash"]]
    for e in manifest["estimators"]:
        out += ["", "", "struct %s(Movable):" % e["name"],
                '    """%s"""' % e["doc"].rstrip("."),
                "", "    var member: Member", ""]
        out += init_text(e)
        fit_params = next((m.get("params", []) for m in e["methods"] if m["name"] == "fit"), [])
        for m in e["methods"]:
            out.append("")
            out += method_text(m, fit_params)
        for a in e["attributes"]:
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
    return {OUT: "\n".join(out) + "\n"}
