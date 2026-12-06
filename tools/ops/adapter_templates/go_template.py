# SPDX-License-Identifier: Apache-2.0
"""THE GO TEMPLATE (tools/ops/gen_adapters.py --lang go; lane A-GO, 2026-12-06).

Writes, from capi/mojolearn_api.json, capi/tests/conformance.json and capi/tests/function_conformance.json:

    go/mojolearn/estimators_generated.go        per offered estimator: its type (embedding the runtime's *Model),
                                                New<Estimator>, one functional option per parameter, one Go method
                                                per offered Python method, one typed accessor per fitted attribute,
                                                and the method data the runtime reads; the ABI version and schema
                                                hash the runtime compares at load
    go/mojolearn/functions_generated.go         per offered function: its wrapper and one option per parameter
    go/mojolearn/constants_generated.go         the public constants
    go/mojolearn/conformance_generated_test.go  the conformance cases as Go data (conformance_test.go replays them)

The runtime is hand-written and generic: go/mojolearn/runtime.go (cgo). What this template knows is Go's IDIOM
only; every estimator, parameter, method, attribute, function and constant comes from the manifest.

ABI 10 (lane A3-GO): per estimator also Load<Estimator> / Load<Estimator>File (model files) and Clone; a method whose
outputs are a RESULT returns Outputs (get_feature_names_out: Labels); Python's container methods take Go's names
(PROTOCOL_NAMES: Len, Items, At); a method without X takes y alone or nothing; partial_fit takes the Classes keyword;
a TRANSFORM may take y (text labels); an attribute shaped by the state (or of rank 3) is a Tensor; a handle-valued
attribute gives new models ([]*Model). Go's method offer is go_offer_reason (offer.py's rules less what this runtime
serves).

NAMES (one rule; a collision is refused by the generator, never resolved silently):
    Pascal(s) = the parts of s split at "_" and ".", each with its first letter upper-cased, joined (n_clusters ->
    NClusters, n_features_in_ -> NFeaturesIn, metrics.r2_score -> MetricsR2Score).
    an estimator type: its Python class name as it is (KMeans); its constructor New + it; its restore Restore + it;
    a parameter option: <Estimator> + Pascal(param) (KMeansNClusters); its None form + "None";
    a method: Pascal(method) (fit_predict -> FitPredict), its positional arguments the manifest's `positional`
    order of X and y (go_positional), its keyword options <Estimator> + Pascal(method) + Pascal(param)
    (RandomForestClassifierFitFeatureImportances);
    a fitted attribute's accessor: Pascal(attribute) (cluster_centers_ -> ClusterCenters);
    a function: Pascal(module) + Pascal(name) (MetricsR2Score), its options + Pascal(param); its array arguments
    lowerCamel(name), + "Arg" where that is a Go keyword or predeclared name;
    a constant: Pascal(module) + Pascal(lower(NAME)) (astro.GM_EARTH -> AstroGmEarth).
Every exported name is checked against the runtime's (RUNTIME_NAMES) and every other generated one; a method or
an accessor whose name meets another of its type is left out and listed (rule zero: in words, never dropped).

A parameter whose manifest value type is ONE type besides None takes that Go type (int int64, float float64, bool,
str string, tuple / list ...float64, array *Matrix[float64], estimator Estimator, estimator_list ...ListItem), plus
an <Option>None() when None is allowed; any other (a union, a dict) takes a Value. A required parameter (C7) is a
positional argument of New<Estimator>. Only the options given are sent: the core's defaults hold for the others.

Reads three small JSON files and writes four text files: serial by nature (well under a second).
"""
import json
import math
import re

from adapter_templates import offer

LANG = "go"
PKG = "go/mojolearn"

IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")

# The runtime's own names (go/mojolearn/runtime.go and the hand-written tests): no generated name may take one.
RUNTIME_NAMES = {
    # exported
    "DType", "Float32", "Float64", "Int32", "Int64", "Text", "Boolean", "Number", "Matrix", "NewMatrix", "Vector",
    "Tensor", "Array", "Labels", "Bools", "Error", "LibraryColumn", "Column", "Value", "Int", "Float", "Bool", "Str",
    "None", "Numbers", "MatrixValue", "VectorValue", "Dict", "NumberDict", "Estimator", "Nested", "ListItem", "Item",
    "NamedItem", "Drop", "Passthrough", "NamedDrop", "NamedPassthrough", "NestedList", "Option", "With", "ParamGrid",
    "CallOption", "Keyword", "SampleWeight", "Warning", "Model", "SavedState", "SavedBlock", "Output", "Outputs",
    "ConstPair", "CSR", "Integers", "IntegerMatrix", "Texts", "Classes", "EstimatorRef", "ModelFormat",
    "CoreVersion",
    # unexported (runtime.go, conformance_test.go, runtime_test.go)
    "dtypeLabels", "dtypeOf", "arrayView", "viewOf", "splitText", "packText", "newMatrixOf", "newTensorOf",
    "elemSize", "newError", "kindOf", "lastError", "ccall", "bytesPtr", "textOut", "libOnce", "libErr",
    "checkLibrary", "adapterLock", "lockFor", "wrapState", "gridEntry", "packed", "pack", "estimatorInfo",
    "methodInfo", "nilModel", "newModel", "splitCall", "xSteps", "attributeAs", "attributeScalar",
    "attributeVector", "attributeTensor", "attributeAsLocked", "pinViews", "restoreModel", "loadModel", "loadModelFile", "coreMethod", "function",
    "fnArray", "resultField", "resultOutputs", "rank1or2", "digestCap", "digestRead", "abiVersion",
    "schemaHash", "estimatorInfos", "conformanceSchemaHash", "conformanceFixtures", "conformanceCases",
    "conformanceSkipped", "functionCases", "conformanceFixture", "conformanceRefusal", "conformanceDevice",
    "conformanceMode", "conformanceCase", "conformanceSkip", "functionCase", "functionInlineCase", "functionExpect",
    "posInf", "negInf", "nanValue", "fixtureOf", "infoOf", "caseY", "caseXY", "gpuOnlyHere",
    "expectGPUOnlyRefusal", "withParam", "expectRefusal", "refusedAtStage", "mustModel", "floats", "outputFloats",
    "replayFunctionCase", "textLabels", "expectOwnRefusal", "fitted3",
}
# The methods every estimator type has from the embedded *Model (and Clone, which each type declares), and the
# embedded field itself: a generated method or accessor of the same name would hide or clash with it.
MODEL_MEMBERS = {"Model", "Close", "Digest", "TrainingDigest", "NumericModeUsed", "VendorUsed", "Warnings",
                 "Attribute", "AttributeShape", "Estimators", "WithEstimatorName", "Param", "SetParams", "Save",
                 "MarshalBinary", "WriteFile", "Clone", "EstimatorName", "base"}
# The language's protocol of Python's container methods (manifest "protocol", W1C-GEN section 3 (5)): Go's
# idiomatic names (a Len method, as sort.Interface; Items for the whole sequence; At for an index, as Matrix.At).
PROTOCOL_NAMES = {"len": "Len", "iter": "Items", "getitem": "At"}
# The inputs the Go runtime passes: X (a Matrix, a rank-3 Tensor, a CSR), y, sample_weight (SampleWeight) and a
# partial fit's classes (the Classes keyword, ABI 10).
GO_INPUTS = {"X", "y", "sample_weight", "classes"}
# The operations the runtime names (runtime.go op*): "op" + Pascal(lower(OP)).
RUNTIME_OPS = {"FIT", "PREDICT", "PREDICT_PROBA", "DECISION", "SCORE", "TRANSFORM", "INVERSE_TRANSFORM",
               "PARTIAL_FIT", "PREDICT_STD", "SCORE_SAMPLES"}
# The manifest's element types as the runtime's DType constants and Go element types.
GO_DTYPES = {"F32": "Float32", "F64": "Float64", "I32": "Int32", "I64": "Int64"}
GO_ELEMS = {"F32": "float32", "F64": "float64", "I32": "int32", "I64": "int64"}
# A parameter of one value type: its Go type and the Value it makes from `v`.
GO_SINGLE = {
    "int": ("int64", "Int(v)"),
    "float": ("float64", "Float(v)"),
    "bool": ("bool", "Bool(v)"),
    "str": ("string", "Str(v)"),
    "tuple": ("...float64", "Numbers(v...)"),
    "list": ("...float64", "Numbers(v...)"),
    "array": ("*Matrix[float64]", "MatrixValue(v)"),
    "estimator": ("Estimator", "Nested(v)"),
    "estimator_list": ("...ListItem", "NestedList(v...)"),
}
GO_KEYWORDS = {"break", "case", "chan", "const", "continue", "default", "defer", "else", "fallthrough", "for",
               "func", "go", "goto", "if", "import", "interface", "map", "package", "range", "return", "select",
               "struct", "switch", "type", "var"}
GO_PREDECLARED = {"any", "append", "bool", "byte", "cap", "clear", "close", "comparable", "complex", "copy",
                  "delete", "error", "false", "float32", "float64", "imag", "int", "int32", "int64", "iota", "len",
                  "make", "max", "min", "new", "nil", "panic", "print", "println", "real", "recover", "rune",
                  "string", "true", "uint", "opts"}
# the skip kinds of capi/tests/conformance.json with no case (r_template.py WHOLE_SKIPS)
WHOLE_SKIPS = ("c_pending", "unrouted", "spec", "nested", "own_smoke")  # lanes E1a / W1C-GEN
REFUSED_BY_NAME = ("c_pending", "unrouted")


def pascal(name):
    parts = [p for p in re.split(r"[_.]+", str(name)) if p]
    return "".join(p[0].upper() + p[1:] for p in parts)


def lower_camel(name):
    s = pascal(name)
    s = s[:1].lower() + s[1:]
    return s + "Arg" if s in GO_KEYWORDS or s in GO_PREDECLARED else s


def lower_first(name):
    return name[:1].lower() + name[1:]


def go_str(s):
    """A Go interpreted string literal (JSON's escapes are Go's; UTF-8 written as it is)."""
    return json.dumps(str(s), ensure_ascii=False)


def go_float(x):
    x = float(x)
    if math.isnan(x):
        return "nanValue"
    if math.isinf(x):
        return "posInf" if x > 0 else "negInf"
    return repr(x)


def doc_line(text):
    return " ".join(str(text or "").split())


def sentence(text):
    t = doc_line(text).rstrip(".")
    return t + "." if t else ""


def py_literal(v):
    """A value as Python writes it (for the docs only)."""
    if v is None:
        return "None"
    if v is True:
        return "True"
    if v is False:
        return "False"
    if isinstance(v, str):
        return "'%s'" % v
    if isinstance(v, list):
        return "(%s)" % ", ".join(py_literal(x) for x in v)
    return repr(v)


class Names:
    """Every Go identifier the package declares: the runtime's and the generated ones; a second taker is refused."""

    def __init__(self):
        self.seen = {n: "the runtime (go/mojolearn/runtime.go)" for n in RUNTIME_NAMES}
        self.left_estimators = set()  # lane FIX-TEMPLATES: the estimators estimators_go LEFT (no conformance row)

    def take(self, ident, origin):
        if not IDENT.match(ident):
            raise ValueError("go_template: %s gives %r, which is not a Go identifier: add a naming rule" % (
                origin, ident))
        if ident in self.seen:
            raise ValueError("go_template: %s and %s both give the Go name %s: add a naming rule" % (
                self.seen[ident], origin, ident))
        self.seen[ident] = origin
        return ident


# ---- what Go offers (offer.py, then the runtime's call forms) ----------------------------------------------------


def y_input(m):
    return next((i for i in m["inputs"] if i["name"] == "y"), None)


def go_positional(m):
    """Go's positional arguments of a method: the manifest's `positional` names (Python's positional order, lane
    P3-W1B) that the runtime passes as arrays, X and y, in that order (y only where the C call takes it: Python's
    ignored y=None of an unsupervised fit is not a Go argument); every other input is an option (SampleWeight).
    Rule zero: a method without the order, or whose order the Go form cannot follow, is refused in words."""
    order = m.get("positional")
    if order is None:
        raise ValueError("go_template: method %s carries no `positional` order: regenerate capi/mojolearn_api.json "
                         "(python3 tools/ops/gen_member_schema.py)" % m["name"])
    takes = {i["name"] for i in m["inputs"]}
    names = [n for n in order if n in ("X", "y") and n in takes]
    # lane A3-GO: a method without X (a label transformer's y, a forecaster's series, __len__) takes y alone or
    # nothing (mojolearn_member_call_named and mojolearn_member_fit take x NULL)
    if names not in ([], ["y"], ["X"], ["X", "y"]):
        raise ValueError("go_template: method %s has the positional order %s: the Go form passes X then y; add a "
                         "rule" % (m["name"], order))
    return [{"X": "x", "y": "y"}[n] for n in names]


def go_estimator_reason(e):
    """Why Go does not offer the estimator, or None: offer.py's reason, except a fit offer.py leaves out for a reason
    this runtime serves (a fit without X: a forecaster's series, a label transformer's y; a rank-3 X)."""
    reason = offer.estimator_reason(e)
    if reason and reason.startswith("fit "):
        fit = next((m for m in e["methods"] if m["name"] == "fit"), None)
        if fit is not None and go_offer_reason(fit) is None:
            return None
    return reason


def go_method_name(m):
    """The Go name of a method: its protocol's (Len, Items, At) for a container method, else Pascal(name)."""
    return PROTOCOL_NAMES.get(m.get("protocol")) or pascal(m["name"])


def go_offer_reason(m):
    """Why Go does not offer the method, or None. offer.py's rules (method_reason) less what this runtime serves since
    ABI 10 (lane A3-GO): a method without X; a RESULT method (several or data-sized outputs, get_feature_names_out's
    names, a splitter's folds, a container's items); partial_fit's classes; a rank-3 X (a Tensor). Then the runtime's
    call forms (go_method_reason)."""
    if m.get("c_pending"):
        return "C path: %s" % m["c_pending"]
    if any(i.get("scalar") for i in m["inputs"]):
        return offer.method_reason(m)
    other = [i["name"] for i in m["inputs"] if i["name"] not in GO_INPUTS]
    if other:
        return "takes %s: the runtime has no form for it in this pass" % ", ".join(other)
    outputs = m.get("outputs", [])
    if m["output"]["form"] != "result" and (len(outputs) > 1 or any(o["kind"] == "data" for o in outputs)):
        # the header sizes ONE output per ask (mojolearn_member_outputs answers op's output; method_output gives the
        # second's rank and dtype, not its extents; a query whose k the inputs do not give, kneighbors', is refused),
        # and mojolearn_member_call_named keeps a RESULT only for a method of form "result" (core/member_host_door.mojo
        # member_host_call: `wants_result` reads record.returns_result), so no call form reads these outputs: audit-a3-go
        # SHARED NEED 2 (call_named keeps a rows-form method's outputs in its RESULT when n_dst is 0 and result is given,
        # as mojolearn_function_call keeps an output whose dst is NULL); then they are Model.callResult's
        return ("gives %s: several outputs no header call sizes or keeps in a RESULT (audit-a3-go SHARED NEED 2)"
                % ", ".join(o["name"] for o in outputs))
    return go_method_reason(m)


def labels_output(o):
    return o.get("role") == "class_codes" or o.get("dtype") == "labels"


def go_method_reason(m):
    """Why the Go runtime does not offer a method offer.py offers, or None."""
    op, o = m["op"], m["output"]
    form = o["form"]
    y = y_input(m)
    if op == "NAMES":
        # get_feature_names_out (decision (a)): the core answers it with one TEXT field (Model.names)
        return None if form == "result" else "Go runtime: a NAMES method of form %s" % form
    if op not in RUNTIME_OPS:
        return "Go runtime: the operation %s has no call form in this runtime" % op
    if form == "result":
        # mojolearn_member_call_named with no dst, the RESULT read by name (Model.callResult); a FIT of that form takes
        # its fit_output as the flags' query field (ABI 10)
        if op == "FIT" and m.get("fit_output") not in RUNTIME_OPS:
            return "Go runtime: a RESULT fit without a fit_output operation"
        return None
    if op in ("FIT", "PARTIAL_FIT"):
        if y is not None and y.get("class_codes") and not y.get("labels"):
            return "Go runtime: y of class codes the core does not take as labels (the runtime passes labels only)"
        if op == "PARTIAL_FIT":
            # ABI 10: a partial fit takes labels, coded against its first call's classes (the Classes keyword)
            if form != "self" or m.get("fit_output"):
                return "Go runtime: a partial_fit with an output has no call form"
            return None
        if not m.get("fit_output"):
            return None if form == "self" else "Go runtime: a fit output of form %s without fit_output" % form
        if m["fit_output"] not in RUNTIME_OPS or form != "rows":
            return "Go runtime: a training output of %s (form %s) has no call form" % (m["fit_output"], form)
        if labels_output(o):
            # the runtime sizes a training output by asking the UNFITTED state (mojolearn_member_outputs); the dtype
            # of class labels is the fit's own y, which that state has not seen
            return "Go runtime: a training output of class labels cannot be typed before the fit"
        if o.get("dtype") not in GO_DTYPES:
            return "Go runtime: a training output of dtype %s has no Go array type" % o.get("dtype")
        return None
    if form == "scalar":
        return None if op == "SCORE" else "Go runtime: a number output of %s (the C call answers one for SCORE)" % op
    if form == "rows":
        if y is not None and op != "TRANSFORM":
            return "Go runtime: takes y on a %s call (the C call reads y for a score or a transform only)" % op
        if not labels_output(o) and o.get("dtype") not in GO_DTYPES:
            return "Go runtime: an output of dtype %s has no Go array type" % o.get("dtype")
        return None
    return "Go runtime: an output of form %s has no call form in this runtime" % form


def attribute_reason(a):
    if a.get("c_pending"):
        # the C library refuses it in these words (mojo_template.py leaves it out the same way)
        return "C path: %s" % a["c_pending"]
    if a.get("state"):
        # ABI 10 decision (d): new models the caller owns (Model.Estimators over mojolearn_estimator_result)
        return None
    dt = a.get("as") or a.get("dtype")
    if dt != "labels" and dt not in GO_ELEMS:
        return "no typed accessor for dtype %s: read it with Attribute" % dt
    return None


def plan(manifest):
    """(offered estimators, left out): offer.py's offer less what the Go runtime has no call form for, and less a
    method or accessor whose Go name meets another of its type. Each estimator carries `offered_methods` and
    `go_attributes` (the attributes with an accessor)."""
    estimators, left = [], []
    for e in manifest["estimators"]:
        why = go_estimator_reason(e)
        if why:
            left.append((e["name"], None, why))
        else:
            estimators.append(dict(e))
    for e in estimators:
        taken = {n: "the embedded *Model" for n in MODEL_MEMBERS}
        keep = []
        for m in e["methods"]:
            why = go_offer_reason(m)
            go = go_method_name(m)
            if why is None and go in taken:
                why = "Go name %s meets %s" % (go, taken[go])
            if why:
                left.append((e["name"], m["name"], why))
                continue
            taken[go] = "the method %s" % m["name"]
            keep.append(m)
        e["offered_methods"] = keep
        attrs = []
        for a in e["attributes"]:
            go = pascal(a["name"])
            why = attribute_reason(a)
            if why is None and go in taken:
                why = "no accessor: its Go name %s meets %s; read it with Attribute" % (go, taken[go])
            if why:
                left.append((e["name"], a["name"], why))
                continue
            taken[go] = "the attribute %s" % a["name"]
            attrs.append(a)
        e["go_attributes"] = attrs
    return estimators, left


def fit_method(e):
    return next((m for m in e["offered_methods"] if m["name"] == "fit"), None)


# ---- parameters -> options -----------------------------------------------------------------------------------------


def param_doc(p):
    text = sentence(p.get("doc"))
    if p.get("choices"):
        text += " One of %s." % ", ".join(py_literal(c) for c in p["choices"])
    if p.get("required"):
        text += " Required."
    elif "default_number" in p:
        text += " Default: %s." % p["default_number"]
    else:
        text += " Default: %s." % py_literal(p.get("default"))
    return text.strip()


def single_type(p):
    """The parameter's one value type besides None, or None (a union, a dict, an unknown word: a Value)."""
    parts = str(p["value"]).split("|")
    rest = [t for t in parts if t != "None"]
    if len(rest) == 1 and rest[0] in GO_SINGLE:
        return rest[0]
    return None


def option_funcs(names, prefix, owner, params, kind, ctor, text_lists=False):
    """The option functions of `params`: kind "Option" (ctor With) or "CallOption" (ctor Keyword). Returns
    (lines, {param name: option function name}). text_lists: a "list" parameter is a list of texts (Texts), as a
    NAMES method's input_features is (the core reads it as TEXT: decision (a))."""
    out, made = [], {}
    lower = {q["name"] for q in params}
    for p in params:
        # NAMING RULE (orchestrator, wave-1 wiring): two parameters that differ only in letter case (kpss_test's and
        # select_d's `d` and `D`, the differencing orders) give one Go name; the one with capitals takes the suffix
        # "Upper" (KpssTestD for d, KpssTestDUpper for D), stated in its doc line by its Python name as every option is
        stem = pascal(p["name"])
        if p["name"] != p["name"].lower() and p["name"].lower() in lower:
            stem += "Upper"
        # lane FIX-TEMPLATES, the second naming rule: an option whose name another Go name of the package already
        # has (an estimator parameter `transform_x` and the keyword `x` of its method `transform` both give
        # <Estimator>TransformX) takes the suffix of its kind: "Option" for a constructor option, "Keyword" for a
        # method keyword; its doc line names the Python parameter, as every option's does
        if prefix + stem in names.seen:
            stem += "Option" if kind == "Option" else "Keyword"
        name = names.take(prefix + stem, "%s parameter %s" % (owner, p["name"]))
        made[p["name"]] = name
        key = go_str(p["name"])
        if p.get("reading") == "param_grid" and kind == "Option":
            out.append("// %s gives one entry of %s (a search's candidates of parameter key in dict number dict); "
                       "give one per (dict, key). %s" % (name, p["name"], param_doc(p)))
            out.append("func %s(dict int, key string, candidates ...Value) Option {" % name)
            out.append("\treturn ParamGrid(dict, key, candidates...)")
            out.append("}")
            out.append("")
            continue
        one = single_type(p)
        if one is not None:
            gotype, conv = GO_SINGLE[one]
            if text_lists and one == "list":
                gotype, conv = "...string", "Texts(v...)"
            out.append("// %s sets %s: %s" % (name, p["name"], param_doc(p)))
            out.append("func %s(v %s) %s { return %s(%s, %s) }" % (name, gotype, kind, ctor, key, conv))
            out.append("")
            if "None" in str(p["value"]).split("|"):
                none = names.take(name + "None", "%s parameter %s (None)" % (owner, p["name"]))
                out.append("// %s sets %s to None." % (none, p["name"]))
                out.append("func %s() %s { return %s(%s, None()) }" % (none, kind, ctor, key))
                out.append("")
        else:
            out.append("// %s sets %s (%s: give a Value, such as Int, Float, Str, Dict or None): %s" % (
                name, p["name"], p["value"], param_doc(p)))
            out.append("func %s(v Value) %s { return %s(%s, v) }" % (name, kind, ctor, key))
            out.append("")
    return out, made


def positional(p, option):
    """A required parameter as a positional argument of New<Estimator>: (formal, the option call that sends it)."""
    arg = lower_camel(p["name"])
    one = single_type(p)
    if one is None:
        return "%s Value" % arg, "%s(%s)" % (option, arg)
    gotype = GO_SINGLE[one][0]
    if gotype.startswith("..."):
        return "%s []%s" % (arg, gotype[3:]), "%s(%s...)" % (option, arg)
    return "%s %s" % (arg, gotype), "%s(%s)" % (option, arg)


# ---- estimators ------------------------------------------------------------------------------------------------------


def method_info(var, m):
    o = m["output"]
    y = y_input(m)
    if labels_output(o):
        dt, default = "dtypeLabels", GO_DTYPES.get(o.get("dtype"), "Float64")
    else:
        dt = GO_DTYPES.get(o.get("dtype"), "Float64")
        default = dt
    fit_output = "op" + pascal(m["fit_output"].lower()) if m.get("fit_output") else "0"
    query = m.get("query")
    # an operation the header names no constant for (NAMES): op 0 here, the core's number read once (callOp)
    by_core = m["op"] not in RUNTIME_OPS
    op = "0" if by_core else "op" + pascal(m["op"].lower())
    no_x = not any(i["name"] == "X" for i in m["inputs"])
    # no width here: every output is sized by the core (mojolearn_member_outputs; a fit output with
    # MOJOLEARN_SIZE_FIT_OUTPUT), the runtime allocates what it answers
    return ("var %s = &methodInfo{name: %s, op: %s, fitOutput: %s, query: %d, takesY: %s, yLabels: %s, "
            "outDType: %s, outDefault: %s, outVector: %s, noX: %s, result: %s, opByCore: %s}" % (
                var, go_str(m["name"]), op, fit_output, -1 if query is None else query,
                "true" if y is not None else "false", "true" if (y is not None and y.get("labels")) else "false",
                dt, default, "true" if (o.get("shape") or "").replace(" ", "") == "[n]" else "false",
                "true" if no_x else "false", "true" if o["form"] == "result" else "false",
                "true" if by_core else "false"))


def return_type(o):
    if labels_output(o):
        return "Array"
    return "*Matrix[%s]" % GO_ELEMS[o["dtype"]]


def method_go(t, m, var, call_options):
    """The Go method of an offered Python method."""
    go = go_method_name(m)
    o = m["output"]
    y = y_input(m)
    args = go_positional(m)
    formals = ("%s Array, " % ", ".join(args)) if args else ""
    x_arg = "x" if "x" in args else "nil"
    y_arg = "y" if "y" in args else "nil"
    on = (" on %s" % " and ".join(a.upper() if a == "x" else a for a in args)) if args else ""
    opts = ""
    if call_options:
        opts = " Its keyword options: %s." % ", ".join(call_options)
    y_doc = ""
    if y is not None and y.get("labels"):
        y_doc = (" y holds the class labels: numbers of any of the four element types, or Labels (text); the core "
                 "encodes them and keeps classes_.")
    elif y is not None:
        y_doc = " y holds the targets (one column per target where the estimator takes several)."
    weights = " SampleWeight gives one weight per row." if any(i["name"] == "sample_weight" for i in m["inputs"]) else ""
    lines = []
    protocol = m.get("protocol")
    if protocol == "len":
        lines.append("// %s is the Python method %s: the number of items (Go's len idiom)." % (go, m["name"]))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (int, error) {" % (t, go, formals))
        lines.append("\tn, err := e.base().score(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("\treturn int(n), err")
        lines.append("}")
    elif protocol == "getitem" and o["form"] == "result":
        # the index is the method's one required keyword (Python's positional ind), a positional argument here
        p = next((q for q in m.get("params", []) if q.get("required")), None)
        if p is None or single_type(p) not in ("int", "float", "str"):
            raise ValueError("go_template: %s has no index parameter of one scalar type: add a rule" % m["name"])
        gotype, conv = GO_SINGLE[single_type(p)]
        lines.append("// %s is the Python method %s: the item at %s (a negative index counts from the end), its "
                     "fields by name.%s" % (go, m["name"], p["name"], opts))
        lines.append("func (e *%s) %s(v %s, opts ...CallOption) (Outputs, error) {" % (t, go, gotype))
        lines.append("\treturn e.base().callResult(%s, %s, %s, append([]CallOption{Keyword(%s, %s)}, opts...))" % (
            var, x_arg, y_arg, go_str(p["name"]), conv))
        lines.append("}")
    elif m["op"] == "NAMES":
        lines.append("// %s returns the Python method %s: the output feature names, as the core answers them from the "
                     "fitted shape.%s" % (go, m["name"], opts))
        lines.append("func (e *%s) %s(opts ...CallOption) (Labels, error) {" % (t, go))
        lines.append("\treturn e.base().names(%s, opts)" % var)
        lines.append("}")
    elif o["form"] == "result":
        what = ", ".join(x["name"] for x in m.get("outputs", [])) or m["name"]
        verb = ("fits the model%s and returns" % on) if m["op"] == "FIT" else ("returns the Python method %s%s:" % (
            m["name"], on))
        lines.append("// %s %s its outputs by name (%s), each read once from the core's RESULT.%s%s%s" % (
            go, verb, what, y_doc, weights, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (Outputs, error) {" % (t, go, formals))
        lines.append("\treturn e.base().callResult(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("}")
    elif m["op"] in ("FIT", "PARTIAL_FIT") and not m.get("fit_output"):
        verb = ("updates the model with one more batch" if m["op"] == "PARTIAL_FIT"
                else "fits the model (a second call refits it)")
        classes = (" Classes gives every class at the first call (Python's classes=)."
                   if any(i["name"] == "classes" for i in m["inputs"]) else "")
        lines.append("// %s %s%s (the Python method %s).%s%s%s%s" % (
            go, verb, on, m["name"], y_doc, weights, classes, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) error {" % (t, go, formals))
        lines.append("\t_, err := e.base().fit(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("\treturn err")
        lines.append("}")
    elif m["op"] == "FIT":
        rt = return_type(o)
        lines.append("// %s fits the model%s and returns the output of %s for its rows, in the same call (the "
                     "Python method %s).%s%s%s" % (go, on, m["fit_output"].lower(), m["name"], y_doc, weights, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (%s, error) {" % (t, go, formals, rt))
        lines.append("\tout, err := e.base().fit(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("\tif err != nil {")
        lines.append("\t\treturn nil, err")
        lines.append("\t}")
        lines.append("\treturn out.(%s), nil" % rt)
        lines.append("}")
    elif o["form"] == "scalar":
        lines.append("// %s returns the Python method %s%s.%s%s%s" % (go, m["name"], on, y_doc, weights, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (float64, error) {" % (t, go, formals))
        lines.append("\treturn e.base().score(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        lines.append("}")
    else:
        rt = return_type(o)
        labels = ""
        if labels_output(o):
            labels = (" The output is in the form of the labels the fit took: a *Matrix[float64], a *Matrix[int64], "
                      "or Labels for a fit on text.")
        per = "one row per row of X" if "x" in args else "one row per value of y"
        ylab = " y holds the labels to transform (numbers, or Labels)." if y is not None else ""
        lines.append("// %s returns the Python method %s's output%s, %s.%s%s%s" % (
            go, m["name"], on, per, ylab, labels, opts))
        lines.append("func (e *%s) %s(%sopts ...CallOption) (%s, error) {" % (t, go, formals, rt))
        if rt == "Array":
            lines.append("\treturn e.base().call(%s, %s, %s, opts)" % (var, x_arg, y_arg))
        else:
            lines.append("\tout, err := e.base().call(%s, %s, %s, opts)" % (var, x_arg, y_arg))
            lines.append("\tif err != nil {")
            lines.append("\t\treturn nil, err")
            lines.append("\t}")
            lines.append("\treturn out.(%s), nil" % rt)
        lines.append("}")
    lines.append("")
    return lines


def accessor_go(t, a):
    go = pascal(a["name"])
    dt = a.get("as") or a["dtype"]
    key = go_str(a["name"])
    doc = "// %s returns the fitted attribute %s: %s" % (go, a["name"], sentence(a.get("doc")))
    if a.get("state"):
        # ABI 10 decision (d): new models the caller owns and closes (one, or one per item of a list)
        return [doc + " Each is a new model the caller owns and closes.",
                "func (e *%s) %s() ([]*Model, error) { return e.base().Estimators(%s) }" % (t, go, key), ""]
    if dt == "labels":
        return [doc + " Its dtype is the labels' the fit took (Labels for a fit on text).",
                "func (e *%s) %s() (Array, error) { return e.base().Attribute(%s) }" % (t, go, key), ""]
    elem = GO_ELEMS[dt]
    if a.get("shape_by_state") or (a.get("rank") or 0) > 2:
        # ABI 10 decision (f): the state's own shape (mojolearn_estimator_attribute_shape), as a Tensor of that rank
        by = " Its rank is the fitted model's own (%s)." % " or ".join(a["shapes"]) if a.get("shapes") else ""
        return [doc + by, "func (e *%s) %s() (*Tensor[%s], error) { return attributeTensor[%s](e.base(), %s) }" % (
            t, go, elem, elem, key), ""]
    if a.get("rank") == 0:
        return [doc, "func (e *%s) %s() (%s, error) { return attributeScalar[%s](e.base(), %s) }" % (
            t, go, elem, elem, key), ""]
    if a.get("rank") == 1:
        return [doc, "func (e *%s) %s() ([]%s, error) { return attributeVector[%s](e.base(), %s) }" % (
            t, go, elem, elem, key), ""]
    return [doc, "func (e *%s) %s() (*Matrix[%s], error) { return attributeAs[%s](e.base(), %s) }" % (
        t, go, elem, elem, key), ""]


def estimator_go(names, e):
    """The Go of one offered estimator, and its info variable."""
    t = names.take(e["name"], "estimator %s" % e["name"])
    if not t[0].isupper():
        raise ValueError("go_template: estimator %s does not start with a capital letter: add a naming rule" % t)
    lc = lower_first(t)
    info = names.take(lc + "Info", "estimator %s (its data)" % t)
    new = names.take("New" + t, "estimator %s (its constructor)" % t)
    out = ["// %s is %s" % (t, sentence(e["doc"])), "//",
           "// Make it with %s; its options are the %s* functions below, and a parameter not given takes the core's "
           "default. Its family has kernels for the devices %s and the numeric modes %s; a program runs on the "
           "column of the core library it is linked with (see Column)." % (
               new, t, ", ".join(e.get("devices", [])), ", ".join(e.get("modes", []))),
           "type %s struct{ *Model }" % t, "",
           "func (e *%s) base() *Model {" % t, "\tif e == nil {", "\t\treturn nil", "\t}", "\treturn e.Model", "}", ""]
    options, made = option_funcs(names, t, "estimator %s" % t, e["params"], "Option", "With")
    # a required param_grid (ParameterGrid, ParameterSampler) is given entry by entry with its ParamGrid options, never
    # as one positional value (its option function takes (dict, key, candidates)); the core refuses it when none is
    # given
    required = [p for p in e["params"] if p.get("required") and p.get("reading") != "param_grid"]
    formals, sends = [], []
    for p in required:
        formal, send = positional(p, made[p["name"]])
        formals.append(formal)
        sends.append(send)
    out.append("// %s makes a %s from the options given. The core checks them now, where the Python constructor "
               "does, and at Fit the others, with the Python class's words (an *Error)." % (new, t))
    out.append("func %s(%s) (*%s, error) {" % (new, ", ".join(formals + ["opts ...Option"]), t))
    if sends:
        out.append("\tm, err := newModel(%s, append([]Option{%s}, opts...))" % (go_str(e["name"]), ", ".join(sends)))
    else:
        out.append("\tm, err := newModel(%s, opts)" % go_str(e["name"]))
    out.append("\tif err != nil {")
    out.append("\t\treturn nil, err")
    out.append("\t}")
    out.append("\treturn &%s{m}, nil" % t)
    out.append("}")
    out.append("")
    restore = names.take("Restore" + t, "estimator %s (its restore)" % t)
    out.append("// %s makes a %s again from what Save kept (a SavedState): made from the same options, every fitted "
               "block imported, its class labels given back. It then predicts, scores and digests as the saved one "
               "did." % (restore, t))
    out += ["func %s(s *SavedState) (*%s, error) {" % (restore, t),
            "\tm, err := restoreModel(%s, s)" % go_str(e["name"]),
            "\tif err != nil {", "\t\treturn nil, err", "\t}", "\treturn &%s{m}, nil" % t, "}", ""]
    # ABI 10: the model file (mojolearn_model_load: the Python package's save format) and scikit-learn's clone
    load = names.take("Load" + t, "estimator %s (its load)" % t)
    load_file = names.take("Load" + t + "File", "estimator %s (its load from a file)" % t)
    out.append("// %s makes a fitted %s from a model file's bytes (MarshalBinary, or the Python package's save): the "
               "core reads and checks the file, its hyperparameters included." % (load, t))
    out += ["func %s(data []byte) (*%s, error) {" % (load, t),
            "\tm, err := loadModel(%s, data)" % go_str(e["name"]),
            "\tif err != nil {", "\t\treturn nil, err", "\t}", "\treturn &%s{m}, nil" % t, "}", ""]
    out.append("// %s is %s of the model file at path (WriteFile)." % (load_file, load))
    out += ["func %s(path string) (*%s, error) {" % (load_file, t),
            "\tm, err := loadModelFile(%s, path)" % go_str(e["name"]),
            "\tif err != nil {", "\t\treturn nil, err", "\t}", "\treturn &%s{m}, nil" % t, "}", ""]
    out.append("// Clone returns scikit-learn's clone of the model: a new unfitted %s of the same parameters, which "
               "the caller owns." % t)
    out += ["func (e *%s) Clone() (*%s, error) {" % (t, t),
            "\tm, err := e.base().clone()",
            "\tif err != nil {", "\t\treturn nil, err", "\t}", "\treturn &%s{m}, nil" % t, "}", ""]
    out += options
    method_vars = []
    for m in e["offered_methods"]:
        var = names.take(lc + pascal(m["name"]) + "Method", "estimator %s method %s (its data)" % (t, m["name"]))
        method_vars.append((m, var))
        out.append(method_info(var, m))
        out.append("")
        call_lines, call_made = option_funcs(names, t + pascal(m["name"]), "estimator %s method %s" % (
            t, m["name"]), m.get("params", []), "CallOption", "Keyword", text_lists=m["op"] == "NAMES")
        out += method_go(t, m, var, list(call_made.values()))
        out += call_lines
    for a in e["go_attributes"]:
        out += accessor_go(t, a)
    fit = next((var for m, var in method_vars if m["name"] == "fit"), None)
    out.append("var %s = &estimatorInfo{name: %s, fit: %s, methods: []*methodInfo{%s}, attributes: []string{%s}}" % (
        info, go_str(e["name"]), fit or "nil", ", ".join(var for _, var in method_vars),
        ", ".join(go_str(a["name"]) for a in e["attributes"])))
    out.append("")
    return out, info


def header(source, what, left):
    lines = ["// Code generated by tools/ops/gen_adapters.py --lang go from %s; DO NOT EDIT." % source,
             "// SPDX-License-Identifier: Apache-2.0", "//", "// %s" % what,
             "// Regenerate with python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py --lang go."]
    if left:
        lines.append("//")
        lines += offer.header_lines(left, "//")
    return lines + ["", "package mojolearn", ""]


def estimators_go(manifest, names):
    estimators, left = plan(manifest)
    out = header("capi/mojolearn_api.json", "The estimators of the Go adapter and the data its runtime "
                 "(runtime.go) reads.", left)
    out += ["// The C API version and the estimator schema the wrappers were made from: the runtime refuses a library",
            "// built from others.",
            "const abiVersion = %d" % manifest["abi_version"], "",
            "const schemaHash int64 = %d" % int(manifest["schema_hash"]), ""]
    infos = []
    for e in estimators:
        # lane FIX-TEMPLATES: an estimator Go cannot name or map is LEFT with its reason, never a raise
        try:
            lines, info = estimator_go(names, e)
        except (ValueError, KeyError) as why:
            names.left_estimators.add(e["name"])
            out += ["// LEFT: %s: %s" % (e["name"], " ".join(str(why).split())), ""]
            continue
        out += lines
        infos.append(info)
    out.append("// estimatorInfos lists every estimator of this file (the conformance tests find them by name).")
    out += go_list("estimatorInfos", "*estimatorInfo", ["\t%s," % i for i in infos])
    return "\n".join(out).rstrip("\n") + "\n"


# ---- functions ----------------------------------------------------------------------------------------------------


def go_functions(manifest):
    out, left = [], []
    for f in manifest.get("functions", []):
        if f.get("c_pending"):
            left.append((f["path"], None, "C path: %s" % f["c_pending"]))
        else:
            out.append(f)
    return out, left


def function_name(f):
    return pascal(f["module"]) + pascal(f["name"]) if f.get("module") else pascal(f["name"])


def function_go(names, f):
    go = names.take(function_name(f), "function %s" % f["path"])
    var = names.take("fn" + go, "function %s (its data)" % f["path"])
    arrays = {a["name"]: a for a in f["arrays"]}
    order = [s["name"] for s in f["signature"] if s["array"]]
    args, entries, docs = [], [], []
    for name in order:
        a = arrays[name]
        arg = lower_camel(name)
        args.append(arg)
        rank = "rank1or2" if isinstance(a["rank"], list) else str(int(a["rank"]))
        entries.append("{%s, %s, %s}" % (go_str(name), arg, rank))
        docs.append("%s (%s%s)" % (arg, "/".join(a["dtypes"]), ", nil: not given" if a.get("optional") else ""))
    if len(set(args)) != len(args):
        raise ValueError("go_template: function %s has two arrays of one Go name (%s): add a naming rule" % (
            f["path"], ", ".join(args)))
    options, made = option_funcs(names, go, "function %s" % f["path"], f["params"], "Option", "With")
    out = ["var %s = &function{path: %s}" % (var, go_str(f["path"])), "",
           "// %s is %s: %s" % (go, f["path"], sentence(f["doc"]))]
    if docs:
        out.append("// Its arrays: %s." % "; ".join(docs))
    if made:
        out.append("// Its options: %s." % ", ".join(made.values()))
    out.append("// It returns the function's outputs by name: %s." % ", ".join(
        "%s (%s)" % (o["name"], o["kind"]) for o in f["outputs"]))
    formals = ("%s Array, " % ", ".join(args)) if args else ""
    out.append("func %s(%sopts ...Option) (Outputs, error) {" % (go, formals))
    if entries:
        out.append("\treturn %s.call([]fnArray{%s}, opts)" % (var, ", ".join(entries)))
    else:
        out.append("\treturn %s.call(nil, opts)" % var)
    out.append("}")
    out.append("")
    return out + options, var


def functions_go(manifest, names):
    functions, left = go_functions(manifest)
    out = header("capi/mojolearn_api.json", "The public functions of the core, one wrapper each.", left)
    made = {}
    for f in functions:
        # lane FIX-TEMPLATES: a function Go cannot name or map is LEFT with its reason (its conformance entry is then a
        # skip: function_cases_go reads `made`), never a raise
        try:
            lines, var = function_go(names, f)
        except (ValueError, KeyError) as why:
            out += ["// LEFT: %s: %s" % (f["path"], " ".join(str(why).split())), ""]
            continue
        out += lines
        made[f["path"]] = var
    return "\n".join(out).rstrip("\n") + "\n", made


# ---- constants ----------------------------------------------------------------------------------------------------


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def const_value(c):
    """(Go declaration keyword, Go expression) of a constant, or None (no Go form: listed)."""
    v = c["value"]
    if c.get("form") == "pairs":
        items = []
        for pair in v:
            if not isinstance(pair, list) or len(pair) != 2:
                return None
            parts = []
            for x in pair:
                if x is None:
                    parts.append("nil")
                elif isinstance(x, bool):
                    parts.append("true" if x else "false")
                elif isinstance(x, int):
                    parts.append("int64(%d)" % x)
                elif isinstance(x, float) and math.isfinite(x):
                    parts.append("float64(%s)" % repr(x))
                elif isinstance(x, str):
                    parts.append(go_str(x))
                else:
                    return None
            items.append("{Key: %s, Value: %s}" % (parts[0], parts[1]))
        return "var", "[]ConstPair{%s}" % ", ".join(items)
    if isinstance(v, bool):
        return "const", "true" if v else "false"
    if isinstance(v, int):
        return "const", "%d" % v
    if isinstance(v, float):
        return ("const", repr(v)) if math.isfinite(v) else None
    if isinstance(v, str):
        return "const", go_str(v)
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v):
            return "var", "[]string{%s}" % ", ".join(go_str(x) for x in v)
        if all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            return "var", "[]int64{%s}" % ", ".join("%d" % x for x in v)
        if all(is_number(x) and math.isfinite(x) for x in v):
            return "var", "[]float64{%s}" % ", ".join(repr(float(x)) for x in v)
        return None
    if isinstance(v, dict):
        vals = list(v.values())
        if all(isinstance(x, int) and not isinstance(x, bool) for x in vals):
            return "var", "map[string]int64{%s}" % ", ".join("%s: %d" % (go_str(k), x) for k, x in v.items())
        if all(is_number(x) and math.isfinite(x) for x in vals):
            return "var", "map[string]float64{%s}" % ", ".join(
                "%s: %s" % (go_str(k), repr(float(x))) for k, x in v.items())
        if all(isinstance(x, str) for x in vals):
            return "var", "map[string]string{%s}" % ", ".join("%s: %s" % (go_str(k), go_str(x)) for k, x in v.items())
        return None
    return None


def constants_go(manifest, names):
    body, left = [], []
    for c in manifest.get("constants", []):
        where = "%s.%s" % (c["module"], c["name"]) if c.get("module") else c["name"]
        decl = const_value(c)
        if decl is None:
            left.append((where, None, "Go: no constant form for its value"))
            continue
        go = names.take(pascal(c["module"]) + pascal(c["name"].lower()) if c.get("module") else
                        pascal(c["name"].lower()), "constant %s" % where)
        body.append("// %s is %s: %s" % (go, where, sentence(c.get("doc"))))
        body.append("%s %s = %s" % (decl[0], go, decl[1]))
        body.append("")
    out = header("capi/mojolearn_api.json", "The public constants of the core.", left)
    return "\n".join(out + body).rstrip("\n") + "\n"


# ---- the conformance cases ------------------------------------------------------------------------------------------


def go_value(kind, v, cols=None):
    """A conformance value (capi/tests/conformance.json "kind" / "value") as a Go Value expression. Lane
    FIX-TEMPLATES: the value is read as its kind first (offer.py `stated_value`: a function schema states kind int,
    value "3", the int 3 the refused call passes; kind bool, value "False", false); a value of no Go form raises
    ValueError, which every caller turns into a LEFT line."""
    v, why = offer.stated_value(kind, v)
    if why:
        raise ValueError("go_template: %s" % why)
    if kind == "array" and v and all(isinstance(row, list) for row in v):
        width = len(v[0])
        if not all(len(row) == width and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in row)
                   for row in v):
            raise ValueError("go_template: an array value that is no matrix of numbers (rank above 2, ragged rows)")
        cols = cols or width
    if kind == "int":
        return "Int(%d)" % int(v)
    if kind == "float":
        return "Float(%s)" % go_float(v)
    if kind == "bool":
        return "Bool(%s)" % ("true" if v else "false")
    if kind == "str":
        return "Str(%s)" % go_str(v)
    if kind == "None":
        return "None()"
    if kind == "numbers":
        return "Numbers(%s)" % ", ".join(go_float(x) for x in v)
    if kind == "array" and cols:
        flat = [x for row in v for x in row]
        return "MatrixValue(&Matrix[float64]{Rows: %d, Cols: %d, Data: []float64{%s}})" % (
            len(v), int(cols), ", ".join(go_float(x) for x in flat))
    if kind == "array":
        return "VectorValue([]float64{%s})" % ", ".join(go_float(x) for x in v)
    raise ValueError("go_template: a conformance value of kind %r has no Go form: add it" % kind)


def refusal_go(r, left=None, owner=""):
    """The stated refusal as a conformanceRefusal, or nil; lane FIX-TEMPLATES: one whose value Go cannot pass as its
    kind is nil, its reason appended to `left` as (owner, reason) (the case replays without it)."""
    if r is None:
        return "nil"
    try:
        value = go_value(r["kind"], r.get("value"), r.get("cols"))
    except ValueError as why:
        if left is None:
            raise
        left.append((owner, "its stated refusal: %s" % why))
        return "nil"
    return "&conformanceRefusal{param: %s, value: %s, stage: %s, text: %s}" % (
        go_str(r["param"]), value, go_str(r.get("stage", "")), go_str(r["text"]))


def fixture_go(name, fx):
    y = "[]float64{%s}" % ", ".join(go_float(v) for v in fx["y"]) if "y" in fx else "nil"
    codes = "[]int32{%s}" % ", ".join("%d" % v for v in fx["y_codes"]) if "y_codes" in fx else "nil"
    return "\t{name: %s, rows: %d, cols: %d, x: []float64{%s}, y: %s, yCodes: %s}," % (
        go_str(name), fx["rows"], fx["cols"], ", ".join(go_float(v) for v in fx["x"]), y, codes)


def conformance_go(conformance, manifest, function_vars, function_conformance, left_estimators=()):
    estimators, _ = plan(manifest)
    served = {e["name"] for e in estimators if fit_method(e) is not None}
    offered = {e["name"] for e in estimators}
    reasons = {e["name"]: go_estimator_reason(e) for e in manifest["estimators"]}
    fixtures = conformance.get("fixtures", {"shared": conformance["fixture"]})
    skipped = []
    for e in conformance["estimators"]:
        if e.get("skip") in WHOLE_SKIPS:
            skipped.append((e["name"], e["skip"]))
        elif e["name"] not in offered:
            skipped.append((e["name"], reasons.get(e["name"]) or "not offered"))
        elif e["name"] in left_estimators:
            skipped.append((e["name"], "LEFT: estimators_generated.go has no Go form for it (its LEFT line)"))
        elif e["name"] not in served:
            skipped.append((e["name"], "Go runtime: its fit is not offered (estimators_generated.go lists why)"))
        else:
            # lane FIX-TEMPLATES: a construct value Go cannot pass as its kind skips the case with its reason
            try:
                for c in e.get("construct", []):
                    go_value(c["kind"], c.get("value"), c.get("cols"))
            except ValueError as why:
                skipped.append((e["name"], "LEFT: a construct value Go cannot pass: %s" % why))
    left = {name for name, _ in skipped}
    refusal_left = []
    for e in conformance["estimators"]:
        if e["name"] not in left:
            refusal_go(e.get("refusal"), refusal_left, e["name"])
    out = header("capi/tests/conformance.json", "The language-neutral conformance cases as Go data; conformance_test.go "
                 "replays them.", [(name, None, why) for name, why in skipped if why not in WHOLE_SKIPS]
                 + [(name, None, "LEFT: %s" % why) for name, why in refusal_left])
    out += ["const conformanceSchemaHash int64 = %d" % int(conformance["schema_hash"]), ""]
    out += go_list("conformanceFixtures", "conformanceFixture", [fixture_go(k, v) for k, v in fixtures.items()])
    out += go_list("conformanceSkipped", "conformanceSkip",
                   ["\t{%s, %s}," % (go_str(name), go_str(why)) for name, why in skipped])
    rows = []
    for e in conformance["estimators"]:
        if e["name"] in left:
            continue
        construct = ", ".join("With(%s, %s)" % (go_str(c["param"]), go_value(c["kind"], c["value"], c.get("cols")))
                              for c in e.get("construct", []))
        dev = e.get("device")
        device = ("&conformanceDevice{param: %s, stage: %s, onCPU: %s, onGPU: %s}" % (
            go_str(dev["param"]), go_str(dev["stage"]), go_str(dev["on_cpu"]["text"]), go_str(dev["on_gpu"]["text"]))
                  if dev else "nil")
        md = e.get("mode")
        mode = ("&conformanceMode{param: %s, stage: %s, onFast: %s}" % (
            go_str(md["param"]), go_str(md["stage"]), go_str(md["on_fast"]["text"])) if md else "nil")
        # W1C-GEN's fit form ("xy", "y_only", "label_counts") and gpu_only (IVFIndex: on the CPU library its fit is
        # refused): conformance_test.go caseXY / gpuOnlyHere, as capi_smoke.c case_fit_of / case_gpu_only_here
        rows.append("\t{estimator: %s, fixture: %s, construct: []Option{%s}, refusal: %s, unknownKeyword: %s, "
                    "labels: %s, targets: %d, digest: %s, device: %s, mode: %s, fitForm: %s, gpuOnly: %s}," % (
                        go_str(e["name"]), go_str(e.get("fixture", "shared")), construct,
                        refusal_go(e.get("refusal"), [], e["name"]),
                        go_str(e["unknown_keyword"]), "true" if e.get("labels") else "false", int(e.get("targets", 0)),
                        "true" if e.get("digest") else "false", device, mode, go_str(e.get("fit_form") or "xy"),
                        "true" if e.get("gpu_only") else "false"))
    out += go_list("conformanceCases", "conformanceCase", rows)
    out += go_list("functionCases", "functionCase", function_cases_go(manifest, function_vars, function_conformance))
    return "\n".join(out).rstrip("\n") + "\n"


def go_list(var, elem, rows):
    """A package-level slice of one element per line; an empty one on one line (gofmt's form)."""
    if not rows:
        return ["var %s = []%s{}" % (var, elem), ""]
    return ["var %s = []%s{" % (var, elem)] + rows + ["}", ""]


def function_cases_go(manifest, function_vars, function_conformance):
    """capi/tests/function_conformance.json's generic cases (spec 4.5), handed over by gen_adapters.py: a c_pending
    function is a skip; the others carry their unknown-keyword text, their stated refusal, their required array count
    and their lanes' cases INLINE (lane P3-W1B: values, arrays as data, expectations, refusal), which
    conformance_test.go replays as capi/tests/function_smoke.c `replay_case` does."""
    cases = (function_conformance or {}).get("functions", [])
    by_path = {f["path"]: f for f in manifest.get("functions", [])}
    out = []
    for c in cases:
        path = c["function"]
        f = by_path.get(path)
        if c.get("skip") or f is None or path not in function_vars:
            out.append("\t{path: %s, skip: %s}," % (go_str(path), go_str(c.get("skip") or "not in the manifest")))
            continue
        required = sum(1 for a in f["arrays"] if not a.get("optional"))
        # lane FIX-TEMPLATES: the stated refusal read as its kind (kind int, value "3": Int(3)); a stated refusal or an
        # inline case Go cannot pass is LEFT with its reason (a comment line in the slice), never a raise
        left = []
        refusal = refusal_go(c.get("refusal"), left, path)
        kept = []
        for n, ic in enumerate(c.get("cases", [])):
            try:
                kept.append(inline_case_go(path, ic))
            except (ValueError, TypeError, KeyError) as why:
                left.append((path, "case %d (%s): %s" % (n, ic.get("source") or "", why)))
        out += ["\t// LEFT: %s: %s" % (p, " ".join(str(why).split())) for p, why in left]
        inline = ", ".join(kept)
        out.append("\t{path: %s, fn: %s, requiredArrays: %d, unknownKeyword: %s, refusal: %s, "
                   "cases: []functionInlineCase{%s}}," % (go_str(path), function_vars[path], required,
                                                         go_str(c.get("unknown_keyword", "")), refusal, inline))
    return out


def case_value_go(path, v):
    """A case's named value (gen_function_schema.py CASE_VALUE_KEYS: key, kind, number | integer | text | tuple) as
    the Value the C runner passes: an int's exact integer, a float's or a bool's number, a text, None, a tuple."""
    kind = v.get("kind")
    # lane FIX-TEMPLATES: each kind's own field read AS that kind (offer.py `stated_value`); one that does not read
    # as its kind raises ValueError, which function_cases_go turns into a LEFT line
    if kind == "numbers":
        return "Numbers(%s)" % ", ".join(go_float(x) for x in v.get("tuple", []))
    if kind == "float" and isinstance(v.get("number"), str):
        return "Float(%s)" % go_float(v["number"])  # "inf" / "-inf" / "nan" (go_float reads them through float())
    field = {"int": "integer", "float": "number", "bool": "integer", "str": "text"}.get(kind)
    raw = v.get(field) if field else None
    if raw is None and kind in ("int", "bool"):
        raw = v.get("number", 0)
    if raw is None and kind in ("float", "str"):
        raw = 0.0 if kind == "float" else ""
    if kind not in ("int", "float", "bool", "str", "None"):
        raise ValueError("go_template: function %s: a case value of kind %r has no Go form" % (path, kind))
    return go_value(kind, raw)


def case_number_go(x, dtype):
    """One array element of a case in its Go element type ("inf" / "-inf" / "nan" words included)."""
    if dtype in ("I32", "I64"):
        return "%d" % int(x)
    s = go_float(x)
    return "float32(%s)" % s if dtype == "F32" and s in ("nanValue", "posInf", "negInf") else s


def case_array_go(path, a):
    """A case's array (CASE_ARRAY_KEYS: key, dtype, rows, cols (0: a vector), data) as the fnArray the runner
    passes: a vector of rank 1, a rows x cols matrix of rank 2 (function_smoke.c `ranked`)."""
    if a.get("dtype") not in GO_ELEMS:
        raise ValueError("go_template: function %s: a case array of dtype %r has no Go form: add it" % (
            path, a.get("dtype")))
    elem = GO_ELEMS[a["dtype"]]
    data = "[]%s{%s}" % (elem, ", ".join(case_number_go(x, a["dtype"]) for x in a["data"]))
    cols = int(a.get("cols", 0))
    if cols == 0:
        return "{name: %s, array: Vector(%s), rank: 1}" % (go_str(a["key"]), data)
    return "{name: %s, array: &Matrix[%s]{Rows: %d, Cols: %d, Data: %s}, rank: 2}" % (
        go_str(a["key"]), elem, int(a["rows"]), cols, data)


def inline_case_go(path, ic):
    """One inline case (gen_function_schema.py `inline_case`) as a functionInlineCase literal."""
    values = ", ".join("With(%s, %s)" % (go_str(v["key"]), case_value_go(path, v)) for v in ic.get("values", []))
    arrays = ", ".join(case_array_go(path, a) for a in ic.get("arrays", []))
    expect = ", ".join("{name: %s, values: []float64{%s}, tolerance: %s}" % (
        go_str(x["name"]), ", ".join(go_float(v) for v in x.get("values", [])), go_float(x.get("tolerance", 0)))
        for x in ic.get("expect", []))
    return ("{source: %s, values: []Option{%s}, arrays: []fnArray{%s}, expect: []functionExpect{%s}, refusal: %s}" % (
        go_str(ic.get("source") or ""), values, arrays, expect, go_str(ic.get("refusal") or "")))


def render(manifest, conformance, function_conformance=None):
    """The Go files; `function_conformance` is capi/tests/function_conformance.json, handed over by gen_adapters.py
    (lane P3-W1B: its cases inline; this template reads no file itself)."""
    names = Names()
    estimators = estimators_go(manifest, names)
    functions, function_vars = functions_go(manifest, names)
    constants = constants_go(manifest, names)
    files = {PKG + "/estimators_generated.go": estimators,
             PKG + "/functions_generated.go": functions,
             PKG + "/constants_generated.go": constants,
             PKG + "/conformance_generated_test.go": conformance_go(conformance, manifest, function_vars,
                                                                     function_conformance, names.left_estimators)}
    return {path: _multi_line_funcs(text) for path, text in files.items()}


_ONE_LINE_FUNC = re.compile(r"^(func .*) \{ return (.*) \}$")


def _gofmt_comment(line):
    """A comment line as gofmt leaves it: gofmt (Go 1.19+ doc comments) rewrites a pair of backquotes into a left
    curly quote and a pair of single quotes into a right one, so the schema's reST ``code`` (and a Python '') would
    be rewritten (the build's gofmt.diff: every hunk was a ``...`` in a doc comment). The generator writes Go's own
    forms instead: `code` in single backquotes, and "" for an empty text. Code lines are left alone."""
    if not line.lstrip(" \t").startswith("//"):
        return line
    while "``" in line:
        line = line.replace("``", "`")
    return line.replace("''", '""')


def _multi_line_funcs(text):
    """Every `func ... { return X }` on three lines: gofmt keeps the one-line form only for a short body and
    rewrites a longer one, so the generated file would not be gofmt-clean; the three-line form always is. Every
    comment line in gofmt's form (_gofmt_comment)."""
    out = []
    for line in text.split("\n"):
        m = _ONE_LINE_FUNC.match(line)
        out.extend([m.group(1) + " {", "\treturn " + m.group(2), "}"] if m else [_gofmt_comment(line)])
    return "\n".join(out)
