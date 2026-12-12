# SPDX-License-Identifier: Apache-2.0
"""THE CASE TABLES OF THE CROSS-LANGUAGE IDENTITY RUNNERS, from tests/xlang_identity/cases/cases.json (lane
xlang-identity, 2026-12-06).

A runner of tests/xlang_identity/<lang>/ makes every case's estimator through its language's PUBLIC generated wrapper,
fits it, calls the listed methods and reads the listed attributes. Python reads cases.json itself. The other languages
have no JSON reader at hand (C, C++, Mojo, Julia and R without packages) or need each case as typed code (C++, Go,
Rust, Mojo: one typed constructor, fit and accessor per estimator), so this writes, per language, the cases in that
language from the one JSON:

    c/cases_generated.h          a data table the C runner walks with the by-name C calls (the raw C surface)
    cpp/cases_generated.hpp      one function per case over cpp/include/mojolearn/estimators.hpp
    go/cases_generated.go        one function per case over go/mojolearn (package main of the Go runner)
    rust/src/cases_generated.rs  one function per case over the mojolearn crate
    mojo/cases_generated.mojo    one function per case over mojo_api/estimators_generated.mojo
    julia/cases_generated.jl     a data table the Julia runner walks (constructors and methods by name)
    r/cases_generated.R          a data table the R runner walks (constructors by their R names)

Every case is checked against capi/mojolearn_api.json first: the estimator, each parameter, each method and attribute
must exist, and each output's dtype must be the schema's (the core's dtype the runners write). Names that differ by
language come from the adapter templates themselves (tools/ops/adapter_templates: Go's Pascal names, R's constructor
names, Mojo's parameter types), so a runner calls what the generator of that adapter wrote.

    python3 tools/ops/gen_xlang_identity.py            writes the seven files
    python3 tools/ops/gen_xlang_identity.py --check    rc 1 when a file differs from what cases.json gives

One small serial pass by nature (eight cases, seven short files).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter_templates import go_template, mojo_template, r_template  # noqa: E402
from adapter_templates import plan  # noqa: E402  (lane thin4-core: a parameter's plan for the Go field's type)

CASES = ROOT / "tests/xlang_identity/cases/cases.json"
MANIFEST = ROOT / "src/capi/mojolearn_api.json"  # under the import root src/ (2026-12-09)
BASE = ROOT / "tests/xlang_identity"
OUTS = {
    "c": BASE / "c/cases_generated.h",
    "cpp": BASE / "cpp/cases_generated.hpp",
    "go": BASE / "go/cases_generated.go",
    "rust": BASE / "rust/src/cases_generated.rs",
    "mojo": BASE / "mojo/cases_generated.mojo",
    "julia": BASE / "julia/cases_generated.jl",
    "r": BASE / "r/cases_generated.R",
}
SOURCE = "tests/xlang_identity/cases/cases.json"
KINDS = ("int", "float", "bool", "str")
DTYPES = ("F32", "F64", "I32", "I64")


class CaseError(ValueError):
    pass


# ---- reading and checking


def steps(case):
    """The case's outputs in order: the fit's own output (fit_transform) first, then the listed ones."""
    out = []
    fo = case["fit"].get("output")
    if fo is not None:
        out.append(dict(fo, method=case["fit"]["method"], X=case["fit"]["X"], fit=True))
    out.extend(case["outputs"])
    return out


def check(spec, manifest):
    estimators = {e["name"]: e for e in manifest["estimators"]}
    arrays = spec["arrays"]
    seen = set()
    for a in arrays.values():
        if a["dtype"] not in ("F32", "I32") or len(a["shape"]) not in (1, 2):
            raise CaseError("an input is a float32 matrix or vector, or an int32 vector of classes: %r" % a)
    for c in spec["cases"]:
        cid = c["id"]
        if cid in seen or not cid.replace("_", "").isalnum() or not cid[0].isalpha():
            raise CaseError("case id %r: unique, letters, digits and _" % cid)
        seen.add(cid)
        e = estimators.get(c["estimator"])
        if e is None:
            raise CaseError("%s: no estimator %s in %s" % (cid, c["estimator"], MANIFEST))
        params = {p["name"]: p for p in e["params"]}
        for p in c["params"]:
            if p["name"] not in params:
                raise CaseError("%s: %s has no parameter %s" % (cid, e["name"], p["name"]))
            if p["kind"] not in KINDS:
                raise CaseError("%s: parameter %s kind %r (one of %s)" % (cid, p["name"], p["kind"], KINDS))
            if p["kind"] not in params[p["name"]]["value"].split("|"):
                raise CaseError("%s: parameter %s takes %s, not %s" % (cid, p["name"], params[p["name"]]["value"],
                                                                         p["kind"]))
        methods = {m["name"]: m for m in e["methods"]}
        attrs = {a["name"]: a for a in e.get("attributes", [])}
        fit = c["fit"]
        if fit["method"] not in methods or methods[fit["method"]]["op"] != "FIT":
            raise CaseError("%s: %s has no fit method %s" % (cid, e["name"], fit["method"]))
        for k in ("X", "y"):
            if k in fit and fit[k] not in arrays:
                raise CaseError("%s: fit %s %r is not an array of cases.json" % (cid, k, fit[k]))
        if (fit.get("output") is None) != (methods[fit["method"]]["output"]["form"] == "self"):
            raise CaseError("%s: fit method %s returns %s: give its output exactly when it has one" % (
                cid, fit["method"], methods[fit["method"]]["output"]["form"]))
        names = set()
        for o in steps(c):
            if o["name"] in names or not o["name"].replace("_", "").isalnum():
                raise CaseError("%s: output name %r: unique, letters, digits and _" % (cid, o["name"]))
            names.add(o["name"])
            if o["dtype"] not in DTYPES:
                raise CaseError("%s.%s: dtype %r" % (cid, o["name"], o["dtype"]))
            if "method" in o:
                m = methods.get(o["method"])
                if m is None or m["output"]["form"] != "rows":
                    raise CaseError("%s: %s has no rows method %s" % (cid, e["name"], o["method"]))
                if o["X"] not in arrays or len(arrays[o["X"]]["shape"]) != 2:
                    raise CaseError("%s.%s: X %r is not a matrix of cases.json" % (cid, o["name"], o["X"]))
                if m["output"]["dtype"] != o["dtype"]:
                    raise CaseError("%s.%s: the schema's dtype is %s, cases.json says %s" % (
                        cid, o["name"], m["output"]["dtype"], o["dtype"]))
                if o.get("role", "values") != m["output"]["role"]:
                    raise CaseError("%s.%s: the schema's role is %s" % (cid, o["name"], m["output"]["role"]))
            else:
                a = attrs.get(o["attribute"])
                if a is None:
                    raise CaseError("%s: %s has no attribute %s" % (cid, e["name"], o["attribute"]))
                if a["dtype"] != o["dtype"]:
                    raise CaseError("%s.%s: the schema's dtype is %s, cases.json says %s" % (
                        cid, o["name"], a["dtype"], o["dtype"]))
    return estimators


def lit(text):
    return json.dumps(text)


def num(v):
    return repr(float(v))


HEADER = "GENERATED by tools/ops/gen_xlang_identity.py from %s; do not edit." % SOURCE


# ---- C: a data table


def c_text(spec, estimators):
    kind_word = {"int": "MOJOLEARN_VALUE_INT", "float": "MOJOLEARN_VALUE_FLOAT", "bool": "MOJOLEARN_VALUE_BOOL",
                 "str": "MOJOLEARN_VALUE_TEXT"}
    L = ["/* SPDX-License-Identifier: Apache-2.0 */", "/* %s */" % HEADER,
         "/* The types are tests/xlang_identity/c/run_cases.c's (xl_array, xl_param, xl_output, xl_case). */", ""]
    L.append("static const xl_array XL_ARRAYS[] = {")
    for name, a in spec["arrays"].items():
        rows = a["shape"][0]
        cols = a["shape"][1] if len(a["shape"]) == 2 else 1
        L.append("    {%s, %s, %s, %d, %d, %d}," % (lit(name), lit(a["file"]), lit(a["dtype"]), rows, cols,
                                                    a.get("classes", 0)))
    L += ["};", "#define XL_N_ARRAYS %d" % len(spec["arrays"]), ""]
    for c in spec["cases"]:
        cid = c["id"]
        L.append("static const xl_param XL_P_%s[] = {" % cid)
        for p in c["params"]:
            v = p["value"]
            if p["kind"] == "str":
                L.append("    {%s, %s, 0.0, 0, %s}," % (lit(p["name"]), kind_word["str"], lit(v)))
            elif p["kind"] == "bool":
                L.append("    {%s, %s, %s, %d, NULL}," % (lit(p["name"]), kind_word["bool"], "1.0" if v else "0.0",
                                                         1 if v else 0))
            elif p["kind"] == "int":
                L.append("    {%s, %s, %s, %dLL, NULL}," % (lit(p["name"]), kind_word["int"], num(v), int(v)))
            else:
                L.append("    {%s, %s, %s, 0, NULL}," % (lit(p["name"]), kind_word["float"], num(v)))
        L.append("};")
        L.append("static const xl_output XL_O_%s[] = {" % cid)
        for o in steps(c):
            L.append("    {%s, %s, %s, %s, %s, %s, %d}," % (
                lit(o["name"]), lit(o["method"]) if "method" in o else "NULL",
                lit(o["attribute"]) if "attribute" in o else "NULL", lit(o["X"]) if "X" in o else "NULL",
                lit(o["dtype"]), lit(o.get("role", "values")), 1 if o.get("fit") else 0))
        L.append("};")
    L.append("static const xl_case XL_CASES[] = {")
    for c in spec["cases"]:
        f = c["fit"]
        L.append("    {%s, %s, %d, XL_P_%s, %s, %s, %s, %d, XL_O_%s}," % (
            lit(c["id"]), lit(c["estimator"]), len(c["params"]), c["id"], lit(f["method"]), lit(f["X"]),
            lit(f["y"]) if f.get("y") else "NULL", len(steps(c)), c["id"]))
    L += ["};", "#define XL_N_CASES %d" % len(spec["cases"]), ""]
    return "\n".join(L)


# ---- C++: one function per case

CPP_TYPES = {"F32": "float", "F64": "double", "I32": "std::int32_t", "I64": "std::int64_t"}


def cpp_value(p):
    v = p["value"]
    if p["kind"] == "str":
        return "mojolearn::Value(std::string(%s))" % lit(v)
    if p["kind"] == "bool":
        return "mojolearn::Value(%s)" % ("true" if v else "false")
    if p["kind"] == "int":
        return "mojolearn::Value(static_cast<std::int64_t>(%d))" % int(v)
    return "mojolearn::Value(%s)" % num(v)


def cpp_text(spec, estimators):
    L = ["// SPDX-License-Identifier: Apache-2.0", "// %s" % HEADER,
         "// Included by tests/xlang_identity/cpp/run_cases.cpp after its xl:: helpers.", "#pragma once", ""]
    L.append("inline const xl::ArraySpec XL_ARRAYS[] = {")
    for name, a in spec["arrays"].items():
        L.append("    {%s, %s, %s, %d, %d, %d}," % (lit(name), lit(a["file"]), lit(a["dtype"]), a["shape"][0],
                                                    a["shape"][1] if len(a["shape"]) == 2 else 0,
                                                    a.get("classes", 0)))
    L += ["};", ""]
    for c in spec["cases"]:
        cid, est, f = c["id"], c["estimator"], c["fit"]
        L.append("inline void xl_case_%s(const xl::Inputs &in, const std::string &out) {" % cid)
        L.append("    mojolearn::%s::Params params;" % est)
        for p in c["params"]:
            L.append("    params.%s = %s;" % (p["name"], cpp_value(p)))
        L.append("    mojolearn::%s model(params);" % est)
        fit_args = "in.x(%s)" % lit(f["X"]) + (", in.y(%s)" % lit(f["y"]) if f.get("y") else "")
        if f.get("output") is None:
            L.append("    model.%s(%s);" % (f["method"], fit_args))
        for o in steps(c):
            T = CPP_TYPES[o["dtype"]]
            if o.get("fit"):
                expr = "model.%s<%s>(%s)" % (o["method"], T, fit_args)
            elif "method" in o:
                expr = "model.%s<%s>(in.x(%s))" % (o["method"], T, lit(o["X"]))
            else:
                expr = "model.%s<%s>()" % (o["attribute"], T)
            L.append("    xl::put(out, %s, %s, %s, %s);" % (lit(cid), lit(o["name"]), expr, lit(o["dtype"])))
        L.append("}")
        L.append("")
    L.append("inline const xl::Case XL_CASES[] = {")
    for c in spec["cases"]:
        L.append("    {%s, xl_case_%s}," % (lit(c["id"]), c["id"]))
    L += ["};", ""]
    return "\n".join(L)


# ---- Go: one function per case

def go_value(p):
    v = p["value"]
    if p["kind"] == "int":
        return "ml.Int(%d)" % int(v)
    if p["kind"] == "float":
        return "ml.Float(%s)" % num(v)
    if p["kind"] == "bool":
        return "ml.Bool(%s)" % ("true" if v else "false")
    return "ml.Str(%s)" % lit(v)


def _go_param(est, name):
    """The plan of constructor parameter `name` of manifest estimator `est` (adapter_templates/plan.py param_plan),
    refused for a required one (New's positional argument: no case gives one) or an unknown one."""
    q = next((x for x in est.get("params", []) if x.get("name") == name), None)
    if q is None:
        raise CaseError("%s has no parameter %s" % (est.get("name"), name))
    if q.get("required"):
        raise CaseError("%s.%s is required: Go takes it as New's argument, which the cases do not render"
                        % (est.get("name"), name))
    return plan.param_plan(q)


def go_some(est, p):
    """The value inside ml.Some(...) for the field's Go type (go_template.param_fields): an int, float64, bool or
    string field takes the Go literal (a float always with its point or exponent), any other a Value (go_value)."""
    gotype = go_template.param_fields(_go_param(est, p["name"]))[0][1]
    v = p["value"]
    if gotype == "int":
        return "%d" % int(v)
    if gotype == "float64":
        return num(v)
    if gotype == "bool":
        return "true" if v else "false"
    if gotype == "string":
        return lit(v)
    return go_value(p)


def go_params(est, given):
    """New<T>'s argument for the case's parameters `given`: the class's typed struct <T>Params{Field: ml.Some(v)}, each
    field as the Go template names it (go_template.struct_fields over the class's optional parameters, the order
    the template writes them), or nothing for a class of no struct (lane go-api)."""
    optional = [plan.param_plan(q) for q in est.get("params", []) if not q.get("required")
                or q.get("reading") in ("param_grid", "named_arrays", "held_arrays")]
    fields = go_template.struct_fields(optional)
    if not fields:
        if given:
            raise CaseError("%s has no parameter struct in Go, but the case gives %s" % (
                est.get("name"), ", ".join(p["name"] for p in given)))
        return ""
    field = {}
    for f, _gotype, core, option, _doc in fields:
        if not option:
            field.setdefault(core, f)
    parts = []
    for p in given:
        _go_param(est, p["name"])  # (an unknown or required one refused in words)
        if p["name"] not in field:
            raise CaseError("%s.%s is no field of the Go struct" % (est.get("name"), p["name"]))
        parts.append("%s: ml.Some(%s)" % (field[p["name"]], go_some(est, p)))
    return "ml.%sParams{%s}" % (go_template.type_name(est.get("name")), ", ".join(parts))


def go_text(spec, estimators):
    L = ["// SPDX-License-Identifier: Apache-2.0", "",
         "// Code generated by tools/ops/gen_xlang_identity.py from %s; DO NOT EDIT." % SOURCE, "",
         "package main", "", 'import ml "mojolearn.org/go/mojolearn"', ""]
    for c in spec["cases"]:
        cid, est, f = c["id"], c["estimator"], c["fit"]
        fn = "case" + go_template.pascal(cid)
        L.append("func %s(in *inputs, out string) error {" % fn)
        # lane thin4-core (thin4-g1's typed parameter struct, Andrew 2026-12-10): ml.New<T>(ml.<T>Params{Field:
        # ml.Some(v)}), the field named and typed by the Go template's own rule (go_template.params_struct /
        # param_fields); was ml.With(name, value) options, which the Go package no longer has
        # (lane thin6-g1, the table form Andrew decided for Go: ml.New<T>(ml.Set(name, v), ...); lane go-api, brief
        # go-typed: the typed struct again, ml.New<T>(ml.<T>Params{Field: ml.Some(v)}), each field named by the Go
        # template's own rule (go_template.struct_fields over the class's optional parameters) and its value the Go
        # literal of the field's type (go_some); a class of no struct takes no argument)
        L.append("\tm, err := ml.New%s(%s)" % (est, go_params(estimators[est], c["params"])))
        L += ["\tif err != nil {", "\t\treturn err", "\t}", "\tdefer m.Release()"]  # (audit left-rust: the *Model's Close is Release)
        fit_args = "in.x(%s)" % lit(f["X"]) + (", in.y(%s)" % lit(f["y"]) if f.get("y") else "")
        if f.get("output") is None:
            L.append("\tif err := m.%s(%s); err != nil {" % (go_template.pascal(f["method"]), fit_args))
            L += ["\t\treturn err", "\t}"]
        for o in steps(c):
            if o.get("fit"):
                call = "m.%s(%s)" % (go_template.pascal(o["method"]), fit_args)
            elif "method" in o:
                call = "m.%s(in.x(%s))" % (go_template.pascal(o["method"]), lit(o["X"]))
            else:
                call = "m.%s()" % go_template.pascal(o["attribute"])
            L.append("\tif v, err := %s; err != nil {" % call)
            L.append("\t\treturn err")
            L.append("\t} else if err := put(out, %s, %s, v, %s); err != nil {" % (lit(cid), lit(o["name"]),
                                                                                   lit(o["dtype"])))
            L += ["\t\treturn err", "\t}"]
        L += ["\treturn nil", "}", ""]
    L.append("var cases = []xlCase{")
    for c in spec["cases"]:
        L.append("\t{%s, case%s}," % (lit(c["id"]), go_template.pascal(c["id"])))
    L += ["}", ""]
    return "\n".join(L)


# ---- Rust: one function per case


def rust_value(p):
    v = p["value"]
    if p["kind"] == "int":
        return "Value::Int(%d)" % int(v)
    if p["kind"] == "float":
        return "Value::Float(%s)" % num(v)
    if p["kind"] == "bool":
        return "Value::Bool(%s)" % ("true" if v else "false")
    return "Value::Text(String::from(%s))" % lit(v)


def rust_text(spec, estimators):
    L = ["// SPDX-License-Identifier: Apache-2.0", "// %s" % HEADER, "",
         "use crate::{put, ArraySpec, Inputs, Outcome};", "use mojolearn::Value;", ""]
    L.append("pub const ARRAYS: &[ArraySpec] = &[")
    for name, a in spec["arrays"].items():
        L.append("    ArraySpec { name: %s, file: %s, dtype: %s, rows: %d, cols: %d, classes: %d }," % (
            lit(name), lit(a["file"]), lit(a["dtype"]), a["shape"][0], a["shape"][1] if len(a["shape"]) == 2 else 0,
            a.get("classes", 0)))
    L += ["];", ""]
    for c in spec["cases"]:
        cid, est, f = c["id"], c["estimator"], c["fit"]
        L.append("pub fn case_%s(inp: &Inputs, out: &str) -> Outcome {" % cid)
        L.append("    let mut m = mojolearn::%s::builder()" % est)
        for p in c["params"]:
            L.append("        .set(%s, %s)" % (lit(p["name"]), rust_value(p)))
        L.append("        .build()?;")
        fit_args = "inp.x(%s)?" % lit(f["X"]) + (", inp.y(%s)?" % lit(f["y"]) if f.get("y") else "")
        if f.get("output") is None:
            L.append("    m.%s(%s)?;" % (f["method"], fit_args))
        for o in steps(c):
            if o.get("fit"):
                call = "m.%s(%s)?" % (o["method"], fit_args)
            elif "method" in o:
                call = "m.%s(inp.x(%s)?)?" % (o["method"], lit(o["X"]))
            else:
                call = "m.%s()?" % o["attribute"]
            L.append("    put(out, %s, %s, %s.as_slice(), %s)?;" % (lit(cid), lit(o["name"]), call, lit(o["dtype"])))
        L += ["    Ok(())", "}", ""]
    L.append("pub const CASES: &[(&str, fn(&Inputs, &str) -> Outcome)] = &[")
    for c in spec["cases"]:
        L.append("    (%s, case_%s)," % (lit(c["id"]), c["id"]))
    L += ["];", ""]
    return "\n".join(L)


# ---- Mojo: one function per case


def mojo_value(p, schema_param):
    """The Mojo argument of a case value, of the type the Mojo template gave the parameter."""
    mojo_type, _ = mojo_template.param_type(schema_param)
    v = p["value"]
    if mojo_type is None:
        raise CaseError("parameter %s has no Mojo form (mojo_template.param_type)" % p["name"])
    if mojo_type == mojo_template.MULTI:
        if p["kind"] == "int":
            return "Value.integer(%d)" % int(v)
        if p["kind"] == "float":
            return "Value.number(%s)" % num(v)
        if p["kind"] == "bool":
            return "Value.boolean(%s)" % ("True" if v else "False")
        return "Value.text(%s)" % lit(v)
    base = mojo_type[len("Optional["):-1] if mojo_type.startswith("Optional[") else mojo_type
    want = {"Int": "int", "Float64": "float", "Bool": "bool", "String": "str"}.get(base)
    if want != p["kind"]:
        raise CaseError("parameter %s is %s in Mojo, the case gives %s" % (p["name"], mojo_type, p["kind"]))
    if p["kind"] == "int":
        return "%d" % int(v)
    if p["kind"] == "float":
        return num(v)
    if p["kind"] == "bool":
        return "True" if v else "False"
    return lit(v)


def mojo_text(spec, estimators):
    arrays = spec["arrays"]
    used = sorted({c["estimator"] for c in spec["cases"]})
    L = ["# SPDX-License-Identifier: Apache-2.0", "# %s" % HEADER,
         "# Imported by tests/xlang_identity/mojo/run_cases.mojo (built with -I src -I tests/xlang_identity/mojo and the",
         "# linker flags of the built library: -Xlinker -L<lib dir> -Xlinker -l<lib name> and its -rpath entries,",
         "# src/mojo_api/LINKING.md; no column define: the column is the linked library's).", "",
         "from mojo_api.member import Value",
         "from mojo_api.functions import DigestOf",
         "from mojo_api.estimators_generated import %s" % ", ".join(used),
         "from xl_io import read_f32, read_i32, put, put_digest", "",
         "comptime XL_CASE_COUNT = %d" % (len(spec["cases"]) + len(spec.get("digests", []))), ""]
    for c in spec["cases"]:
        cid, est, f = c["id"], c["estimator"], c["fit"]
        params = {p["name"]: p for p in estimators[est]["params"]}
        L.append("def case_%s(cases: String, outdir: String) raises:" % cid)
        args = ", ".join("%s=%s" % (p["name"], mojo_value(p, params[p["name"]])) for p in c["params"])
        L.append("    var model = %s(%s)" % (est, args))
        needed = [f["X"]] + ([f["y"]] if f.get("y") else []) + [o["X"] for o in c["outputs"] if "X" in o]
        for name in dict.fromkeys(needed):
            reader = "read_f32" if arrays[name]["dtype"] == "F32" else "read_i32"
            L.append("    var a_%s = %s(cases + %s)" % (name, reader, lit("/" + arrays[name]["file"])))
        xs = arrays[f["X"]]["shape"]
        if f.get("y"):
            k = arrays[f["y"]].get("classes", 0)
            fit_args = "a_%s, a_%s, %d, %d" % (f["X"], f["y"], xs[0], xs[1]) + (", %d" % k if k else "")
        else:
            fit_args = "a_%s, %d, %d" % (f["X"], xs[0], xs[1])
        if f.get("output") is None:
            L.append("    model.%s(%s)" % (f["method"], fit_args))
        for o in steps(c):
            if o.get("fit"):
                call = "model.%s(%s)" % (o["method"], fit_args)
            elif "method" in o:
                s = arrays[o["X"]]["shape"]
                call = "model.%s(a_%s, %d, %d)" % (o["method"], o["X"], s[0], s[1])
            else:
                call = "model.%s()" % o["attribute"]
            L.append("    put(outdir, %s, %s, %s, %s)" % (lit(cid), lit(o["name"]), call, lit(o["dtype"])))
        L.append("")
        L.append("")

    # lane thin3-core (thin3-g3 NEEDS FROM CORE 4): the digest(value) cases (cases.json "digests"), each value built as
    # the Mojo API's TreeValue and digested in the core; written <id>.digest.bin by xl_io `put_digest`
    def mojo_tree(node, out):
        tag, x = next(iter(node.items()))
        if tag == "int":
            out.append("    d.tree.integer(%d)" % x)
        elif tag == "float":
            out.append("    d.tree.real(%s)" % num(x))
        elif tag == "bool":
            out.append("    d.tree.boolean(%s)" % ("True" if x else "False"))
        elif tag == "none":
            out.append("    d.tree.none()")
        elif tag == "text":
            out.append("    d.tree.text_value(%s)" % " + chr(0) + ".join("String(%s)" % lit(p) for p in x.split("\0")))
        elif tag in ("list", "tuple"):
            out.append("    d.tree.%s(%d)" % (tag, len(x)))
            for v in x:
                mojo_tree(v, out)
        else:
            out.append("    d.tree.dict(%d)" % len(x))
            for k, v in x:
                out.append("    d.tree.text_value(String(%s))" % lit(k))
                mojo_tree(v, out)

    digests = spec.get("digests", [])
    for d in digests:
        L += ["def case_%s(cases: String, outdir: String) raises:" % d["id"], "    var d = DigestOf()"]
        mojo_tree(d["value"], L)
        L += ["    put_digest(outdir, %s, d^)" % lit(d["id"]), "", ""]
    every = list(spec["cases"]) + list(digests)
    L.append("def xl_case_id(i: Int) -> String:")
    for k, c in enumerate(every):
        L.append("    if i == %d:" % k)
        L.append("        return String(%s)" % lit(c["id"]))
    L += ['    return String("")', "", ""]
    L.append("def xl_run_case(i: Int, cases: String, outdir: String) raises:")
    for k, c in enumerate(every):
        L.append("    if i == %d:" % k)
        L.append("        case_%s(cases, outdir)" % c["id"])
        L.append("        return")
    L.append('    raise Error("xlang mojo: no case " + String(i))')
    L.append("")
    return "\n".join(L)


# ---- Julia and R: data tables


def jl_str(text):
    return lit(text).replace("$", "\\$")


def jl_value(p):
    v = p["value"]
    if p["kind"] == "str":
        return jl_str(v)
    if p["kind"] == "bool":
        return "true" if v else "false"
    if p["kind"] == "int":
        return "%d" % int(v)
    return num(v)


def julia_text(spec, estimators):
    L = ["# SPDX-License-Identifier: Apache-2.0", "# %s" % HEADER,
         "# Included by tests/xlang_identity/julia/run_cases.jl.", ""]
    L.append("const XL_ARRAYS = Dict{String,Any}(")
    for name, a in spec["arrays"].items():
        L.append("    %s => (file = %s, dtype = %s, shape = (%s), classes = %d)," % (
            jl_str(name), jl_str(a["file"]), jl_str(a["dtype"]), ", ".join(str(e) for e in a["shape"]) +
            ("," if len(a["shape"]) == 1 else ""), a.get("classes", 0)))
    L += [")", ""]
    L.append("const XL_CASES = [")
    for c in spec["cases"]:
        f = c["fit"]
        params = ", ".join(":%s => %s" % (p["name"], jl_value(p)) for p in c["params"])
        L.append("    (id = %s, estimator = %s," % (jl_str(c["id"]), jl_str(c["estimator"])))
        L.append("     params = Pair{Symbol,Any}[%s]," % params)
        L.append("     fit = (method = %s, X = %s, y = %s)," % (jl_str(f["method"]), jl_str(f["X"]),
                                                               jl_str(f["y"]) if f.get("y") else "nothing"))
        L.append("     outputs = [")
        for o in steps(c):
            L.append("         (name = %s, fit = %s, method = %s, attribute = %s, X = %s, dtype = %s, "
                     "role = %s)," % (
                jl_str(o["name"]), "true" if o.get("fit") else "false",
                jl_str(o["method"]) if "method" in o else "nothing",
                jl_str(o["attribute"]) if "attribute" in o else "nothing",
                jl_str(o["X"]) if "X" in o else "nothing", jl_str(o["dtype"]), jl_str(o.get("role", "values"))))
        L.append("     ]),")
    L += ["]", ""]

    # lane thin3-core (thin3-g2 NEEDS FROM CORE 1): the digest(value) cases as tagged tuples
    def jl_node(node):
        tag, x = next(iter(node.items()))
        if tag == "int":
            return "(:int, %d)" % x
        if tag == "float":
            return "(:float, %s)" % num(x)
        if tag == "bool":
            return "(:bool, %s)" % ("true" if x else "false")
        if tag == "none":
            return "(:none, nothing)"
        if tag == "text":
            return "(:text, %s)" % jl_str(x)
        if tag in ("list", "tuple"):
            return "(:%s, Any[%s])" % (tag, ", ".join(jl_node(v) for v in x))
        return "(:dict, Any[%s])" % ", ".join("(%s, %s)" % (jl_str(k), jl_node(v)) for k, v in x)

    L.append("const XL_DIGESTS = [")
    for d in spec.get("digests", []):
        L.append("    (id = %s, value = %s)," % (jl_str(d["id"]), jl_node(d["value"])))
    L += ["]", ""]
    return "\n".join(L)


def r_value(p):
    v = p["value"]
    if p["kind"] == "str":
        return lit(v)
    if p["kind"] == "bool":
        return "TRUE" if v else "FALSE"
    if p["kind"] == "int":
        return "%dL" % int(v)
    return num(v)


def r_text(spec, estimators):
    def opt(v):
        return lit(v) if v is not None else "NULL"

    L = ["# SPDX-License-Identifier: Apache-2.0", "# %s" % HEADER,
         "# Sourced by tests/xlang_identity/r/run_cases.R.", ""]
    L.append("xl_arrays <- list(")
    items = []
    for name, a in spec["arrays"].items():
        items.append("  %s = list(file = %s, dtype = %s, shape = c(%s), classes = %dL)" % (
            name, lit(a["file"]), lit(a["dtype"]), ", ".join("%dL" % e for e in a["shape"]), a.get("classes", 0)))
    L.append(",\n".join(items))
    L += [")", ""]
    L.append("xl_cases <- list(")
    cases = []
    for c in spec["cases"]:
        f = c["fit"]
        params = ", ".join("%s = %s" % (p["name"], r_value(p)) for p in c["params"])
        outs = []
        for o in steps(c):
            outs.append("      list(name = %s, fit = %s, method = %s, attribute = %s, X = %s, dtype = %s, "
                        "role = %s)" % (
                lit(o["name"]), "TRUE" if o.get("fit") else "FALSE", opt(o.get("method")), opt(o.get("attribute")),
                opt(o.get("X")), lit(o["dtype"]), lit(o.get("role", "values"))))
        cases.append("\n".join([
            "  list(id = %s, estimator = %s, ctor = %s," % (lit(c["id"]), lit(c["estimator"]),
                                                          lit(r_template.r_name(c["estimator"]))),
            "    params = list(%s)," % params,
            "    fit = list(method = %s, X = %s, y = %s)," % (lit(f["method"]), lit(f["X"]), opt(f.get("y"))),
            "    outputs = list(\n%s\n    ))" % ",\n".join(outs)]))
    L.append(",\n".join(cases))
    L += [")", ""]

    # lane thin3-core (thin3-g2 NEEDS FROM CORE 1): the digest(value) cases as tagged lists (a text as its raw bytes:
    # an R character cannot hold a NUL)
    def r_node(node):
        tag, x = next(iter(node.items()))
        if tag == "int":
            return "list(tag = \"int\", value = %s)" % (("%dL" % x) if -2 ** 31 < x < 2 ** 31 else ("%d" % x))
        if tag == "float":
            return "list(tag = \"float\", value = %s)" % num(x)
        if tag == "bool":
            return "list(tag = \"bool\", value = %s)" % ("TRUE" if x else "FALSE")
        if tag == "none":
            return "list(tag = \"none\")"
        if tag == "text":
            raw = x.encode("utf-8")
            return "list(tag = \"text\", bytes = as.raw(c(%s)))" % ", ".join("0x%02x" % b for b in raw)
        if tag in ("list", "tuple"):
            return "list(tag = %s, items = list(%s))" % (lit(tag), ", ".join(r_node(v) for v in x))
        return "list(tag = \"dict\", items = list(%s))" % ", ".join(
            "list(%s, %s)" % (lit(k), r_node(v)) for k, v in x)

    L.append("xl_digests <- list(")
    L.append(",\n".join("  list(id = %s, value = %s)" % (lit(d["id"]), r_node(d["value"]))
                        for d in spec.get("digests", [])))
    L += [")", ""]
    return "\n".join(L)


WRITERS = {"c": c_text, "cpp": cpp_text, "go": go_text, "rust": rust_text, "mojo": mojo_text, "julia": julia_text,
           "r": r_text}


#: lane thin2-core: the tagged literal of a digests case's value (cases.json "digests_about")
DIGEST_TAGS = ("int", "float", "bool", "text", "none", "list", "tuple", "dict")


def check_digest_value(v, where):
    """One tagged node of a digests case's value: exactly one tag of DIGEST_TAGS; an int a JSON integer, a float a
    JSON number, a bool, a text, none null, a list / tuple a list of nodes, a dict a list of [text key, node] pairs
    (TEXT KEYS, unique). Returns the node count."""
    if not isinstance(v, dict) or len(v) != 1 or next(iter(v)) not in DIGEST_TAGS:
        raise CaseError("%s: a digest value node is one of {%s: ...}, got %r" % (where, ", ".join(DIGEST_TAGS), v))
    tag, x = next(iter(v.items()))
    if tag == "int" and not (isinstance(x, int) and not isinstance(x, bool)):
        raise CaseError("%s: an int node holds an integer, got %r" % (where, x))
    if tag == "float" and not (isinstance(x, (int, float)) and not isinstance(x, bool)):
        raise CaseError("%s: a float node holds a number, got %r" % (where, x))
    if tag == "bool" and not isinstance(x, bool):
        raise CaseError("%s: a bool node holds true or false, got %r" % (where, x))
    if tag == "text" and not isinstance(x, str):
        raise CaseError("%s: a text node holds a string, got %r" % (where, x))
    if tag == "none" and x is not None:
        raise CaseError("%s: a none node holds null" % where)
    count = 1
    if tag in ("list", "tuple"):
        if not isinstance(x, list):
            raise CaseError("%s: a %s node holds a list of nodes" % (where, tag))
        for i, item in enumerate(x):
            count += check_digest_value(item, "%s.%d" % (where, i))
    if tag == "dict":
        keys = set()
        if not isinstance(x, list):
            raise CaseError("%s: a dict node holds [key, node] pairs" % where)
        for pair in x:
            if not (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)) or pair[0] in keys:
                raise CaseError("%s: a dict entry is [a unique text key, node], got %r" % (where, pair))
            keys.add(pair[0])
            count += check_digest_value(pair[1], "%s.%s" % (where, pair[0]))
    return count


def check_digests(spec, ids):
    """lane thin2-core: the "digests" cases (cases.json "digests_about"): unique ids beside the estimator cases', a
    tagged value, the one output `digest` of dtype I64 shape [8] (its 64 ASCII hex bytes)."""
    for d in spec.get("digests", []):
        did = d.get("id", "")
        if did in ids or not did.replace("_", "").isalnum() or not did[:1].isalpha():
            raise CaseError("digest case id %r: unique, letters, digits and _" % did)
        ids.add(did)
        check_digest_value(d.get("value"), did)
        if d.get("output") != {"name": "digest", "dtype": "I64", "shape": [8]}:
            raise CaseError("%s: the output is {\"name\": \"digest\", \"dtype\": \"I64\", \"shape\": [8]}" % did)


def render():
    spec = json.loads(CASES.read_text())
    manifest = json.loads(MANIFEST.read_text())
    estimators = check(spec, manifest)
    check_digests(spec, {c["id"] for c in spec["cases"]})  # lane thin2-core: the digests cases (no table written)
    return {lang: WRITERS[lang](spec, estimators) for lang in OUTS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    args = ap.parse_args()
    try:
        texts = render()
    except CaseError as e:
        print("gen_xlang_identity: %s" % e)
        return 1
    bad = 0
    for lang, path in OUTS.items():
        text = texts[lang]
        if args.check:
            if not path.is_file() or path.read_text() != text:
                print("gen_xlang_identity: %s is stale (run python3 tools/ops/gen_xlang_identity.py)" %
                      path.relative_to(ROOT))
                bad = 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print("gen_xlang_identity: wrote %s" % path.relative_to(ROOT))
    return bad


if __name__ == "__main__":
    sys.exit(main())
