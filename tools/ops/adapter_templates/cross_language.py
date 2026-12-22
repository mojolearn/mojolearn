# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)
# ============================================================================================================
"""THE CASES OF THE CROSS-LANGUAGE IDENTITY TEST, NORMALIZED ONCE FOR EVERY LANGUAGE (lane w620, 2026-12-21), and the C
language's case runner.

tools/ops/cross_language_cases.txt names the cases (its header gives the form). `cases(plans)` reads it and makes each
case plain data from the conformance documents the plans carry (plans["conformance"]: the fixtures and the estimators'
entries; plans["function_conformance"]: the functions' cases) and the manifest's plans (the fit's inputs, the method's
answer, the function's one output): every value, every array's bytes and every shape is decided HERE, once, so the ten
runners differ only in how their language spells the same calls. Each template's `cross_language_<lang>` writes its
runner from these cases (tools/ops/gen_adapters.py); a case this module cannot make plain is a GAP (`GAPS`, printed by
gen_adapters.py as a note, and failed by the run's verdict: below), never left out in silence.

A normalized case:
  estimator: {"case", "kind": "estimator", "family", "estimator" (the class), "values": [(param, kind, value)] (kind
    int / float / str / bool; the entry's construct values, in its order), "fit" (bool), "x": (rows, cols, [values])
    (float32, row-major, every value exact in float32), "x_steps": 0 for a matrix X, else t > 0: X is of RANK 3, rows
    x t x (cols / t), the same row-major values (lane w620c: CSP's epochs; every runner hands it as its language's
    rank-3 array or descriptor, the C runner with MOJOLEARN_X_STEPS(t)), "y": None | ("labels", [ints]) (int32, handed AS GIVEN) |
    ("targets", [floats]) (float32, 1-D), "method": name or None, "method_dtype", "method_rank" (1 or 2: the answer's
    declared shape "[n]" or "[n,k]"), "parts": the parts printed, in order ("state" when fitted, then the method)}
  function: {"case", "kind": "function", "path", "module", "name", "values": [(key, kind, value)], "arrays": [(key,
    dtype, shape, [values], positional)] (positional arrays first, in the signature's order), "output" (its one
    output's name), "output_dtype", "parts": [output]}

WHAT EVERY RUNNER PRINTS (stdout; tools/ops/cross_language_verdict.py reads it), one line each:
  INSTALL_CHECK report <runtime_report's JSON>     the library it loaded (version, vendor, schema hash)
  XLANG<TAB><case><TAB>state<TAB><the core's fitted digest>
  XLANG<TAB><case><TAB><part><TAB><the digest text><TAB><dtype><TAB><rows>x<cols>[<TAB>held=<dtype>]
  XLANG<TAB><case><TAB><part><TAB>REFUSED<TAB><the error's text, one line>
  XLANG_END<TAB><the number of cases run>
The digest text is the core's answer as the language holds it (the function `digest` answers JSON text: the 64 hex
digits, possibly in JSON quotes); the verdict takes the 64 hex digits and nothing else. An answer's line (every part
but `state`) also names the dtype word (F32, F64, I32, I64) and the rows x cols of the array the language handed to
`digest`, read from that array in the language (never from the case list), so the verdict records what each language
saw and fails when two languages saw another dtype or shape. `held=<dtype>` is printed only by a runner whose language
cannot hold the answer's dtype and hands `digest` an exact retype of what it holds (R's doubles of a float32 answer;
the Mojo API's float64 values of a function's outputs): the record says so, and since every other language hands the
core's own dtype, a retype can never hide an answer of the wrong dtype (its digest then differs from theirs).

THE STATE PART is the core's fitted digest of the model the language built (mojolearn_member_digest): it proves the
language handed the core the same construction values, X and y, not what the language received back. Every other part
is the digest of the bytes the language RECEIVED and holds in its own array, handed back to the core's `digest`.

THE ANSWER'S FORM, ONE RULE FOR EVERY LANGUAGE: the digest hashes the dtype, the extents and the bytes, and the
languages hold a vector differently (MATLAB has no rank-1 array; R and Julia hold matrices column-major), so every
runner hands `digest` each answer as a RANK-2 rows x cols array in its own dtype: a matrix as it is, a vector (rank 1,
or a method's "[n]") as n x 1, a number (rank 0) as 1 x 1. Only the shape words are set; no element is touched, copied
in another order or converted (a language that holds the matrix column-major hands it as such, and its adapter
describes it so: MOJOLEARN_LAYOUT_COLUMN_MAJOR or its strides, and the core reads the same logical row-major
elements; a vector n x 1 is the same bytes in either order; R's doubles of a float32 answer go as as_float32, exact).
An answer of rank above 2 is refused by the runner in words.

A CASE THAT CANNOT BE MADE PLAIN (GAPS) is left out of every runner and printed by gen_adapters.py as a CROSS_LANGUAGE
GAP note; it never fails the generator (whose --check the merge check runs: this test's list must never hold a merge),
and the run's verdict fails on it (rule 4: the case printed nothing), naming it.

CARE (AGENTS.md): nothing here or in a runner touches an adapter's call path. The digest is ONE core call per case
output (mojolearn_member_digest of the fitted state; the public function `digest` of each answer), never a loop over
elements in an adapter; a runner exists only for this test and is run only by it.

Serial by nature: one pass over a list of about fifty lines, once per generator run."""
import math
import os
import struct

from adapter_templates import plan

LANG = "cross_language"
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CASES_FILE = os.path.join(_ROOT, "tools", "ops", "cross_language_cases.txt")

#: the notice every file of the experiment carries at its top (prefixed by its language's comment mark)
NOTICE = (
    "THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).",
    "ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.",
    "It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository",
    "(docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.",
    "Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)",
)

#: the ten languages, in the record's order (C first: the plainest caller)
LANGUAGES = ("c", "cpp", "go", "rust", "julia", "python", "r", "matlab", "lean", "mojo")

#: where each language's runner is written (the name each language's install unit of tools/ops/install_checks.sh takes
#: from <dir>/<INSTALL_PROGRAM>: the program file names of the install checks, in a directory of their own)
RUNNERS = {
    "c": "src/capi/tests/cross_language/cross_language.c",
    "cpp": "cpp/cross_language/cross_language.cpp",
    "go": "go/cross_language/main.go",
    "rust": "rust/cross_language/main.rs",
    "julia": "julia/cross_language/cross_language.jl",
    "python": "python_capi/cross_language/cross_language.py",
    "r": "r/cross_language/cross_language.R",
    "matlab": "matlab/cross_language/cross_language.m",
    "lean": "lean/cross_language/Main.lean",
    "mojo": "src/mojo_api/cross_language/cross_language.mojo",
}

#: (case, why) of every listed case that could not be made plain (gen_adapters.py prints them and fails)
GAPS = []

VALUE_KINDS = ("int", "float", "str", "bool")
DENSE = ("F32", "F64", "I32", "I64")


def notice(mark):
    """The notice as comment lines of a language whose line comment is `mark`."""
    rule = mark + " " + "=" * 108
    return [rule] + ["%s %s" % (mark, line) for line in NOTICE] + [rule]


def read_list(path=CASES_FILE):
    """([(case, kind, target, method, why)], {family: why}) of the case file (its header: the form). A line that is
    not five fields, a kind that is none of estimator / function / family, or a case named twice is refused."""
    entries, families, seen = [], {}, set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 5 or not all(p.strip() for p in parts):
                raise ValueError("%s:%d: not five TAB-separated fields: %r" % (path, n, line))
            name, kind, target, method, why = parts
            if kind == "family":
                if target in families:
                    raise ValueError("%s:%d: family %s is named twice" % (path, n, target))
                families[target] = why
                continue
            if kind not in ("estimator", "function", "attribute"):
                raise ValueError("%s:%d: kind %r is not estimator, function, attribute or family" % (path, n, kind))
            if name in seen:
                raise ValueError("%s:%d: case %s is named twice" % (path, n, name))
            seen.add(name)
            entries.append((name, kind, target, None if method == "-" else method, why))
    return entries, families


def _finite(v):
    """True for a finite number that is not -0.0 (a language whose constants have no negative zero, Go's, would send
    +0.0 for it: the same literal must be the same bits in every language)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(v) and not (v == 0 and math.copysign(1.0, float(v)) < 0)


def _f32_exact(v):
    """True when the number is a float32 exactly (so every language's float32 of it is the same bits)."""
    return _finite(v) and struct.unpack("<f", struct.pack("<f", float(v)))[0] == float(v)


def _value(kind, value):
    """(kind, value) of a construct or function value, or None when it is not a plain value."""
    if kind == "int" and isinstance(value, int) and not isinstance(value, bool):
        return ("int", int(value))
    if kind == "float" and _finite(value):
        return ("float", float(value))
    if kind == "bool" and isinstance(value, (bool, int)):
        return ("bool", bool(value))
    if kind == "str" and isinstance(value, str):
        return ("str", value)
    return None


def _rank_of(shape):
    """1 for a declared answer "[n]", 2 for "[n,k]", None otherwise."""
    if not isinstance(shape, str) or not shape.startswith("[") or not shape.endswith("]"):
        return None
    inner = shape[1:-1]
    if not inner or "..." in inner:
        return None
    return inner.count(",") + 1 if inner.count(",") <= 1 else None


def _commas_of(shape):
    """The comma count of a declared X shape ("[n,f]" 1, "[n,t,f]" 2), None when it is not a plain bracketed shape."""
    if not isinstance(shape, str) or not shape.startswith("[") or not shape.endswith("]") or "..." in shape:
        return None
    return shape.count(",")


def _estimator_case(name, target, method, plans):
    conf = plans.get("conformance") or {}
    # (audit w620a) `Class@lane`: the class made and called as the named verify lane of the case file makes it (its V
    # record, the same plain form as an entry's "verify"): a class with several entries (ImportedTreeModel's XGBoost
    # JSON, LightGBM text and CatBoost JSON models) is reached per entry. A bare class name is its E entry.
    target, _sep, lane = target.partition("@")
    if lane:
        entry = next((e for e in conf.get("verify_lanes") or [] if e.get("name") == lane), None)
        if entry is not None and "verify" not in entry:
            return None, "verify lane %s has no plain form" % lane
    else:
        entry = next((e for e in conf.get("estimators") or [] if e.get("name") == target), None)
    plan = next((e for e in plans["estimators"] if e["name"] == target), None)
    if entry is None or plan is None:
        return None, "%s has no conformance entry%s or no manifest entry" % (target, " " + lane if lane else "")
    if "verify" in entry:
        v = entry["verify"]
        if v.get("estimator") != target:
            return None, "its entry makes %s, not the class itself" % v.get("estimator")
        for key in ("refs", "makes", "grid", "fit_keywords", "calls"):
            if v.get(key):
                return None, "its entry has %s (references or method calls before the fit)" % key
        if v.get("before_fit") or v.get("gpu_only"):
            return None, "its entry fits in two stages or on a GPU only"
        fit_form = v.get("fit_form") or "xy"
        fit = bool(v.get("fit_method"))
        if fit and v.get("fit_method") != "fit":
            return None, "its entry fits with %s, not fit" % v.get("fit_method")
        call = v.get("call")
        if call:
            if call.get("input") != "x" or call.get("keywords"):
                return None, "its entry's call takes another input than the fixture's X"
            if method is not None and method != call.get("method"):
                return None, "the list names %s, the entry calls %s" % (method, call.get("method"))
            method = call.get("method")
        construct, fixture = v.get("construct") or [], v.get("fixture") or entry.get("fixture")
    else:
        fit_form = entry.get("fit_form")
        if not entry.get("digest") or fit_form not in ("xy", "epochs") or entry.get("gpu_only"):
            return None, "its entry has no fitted digest of an X / y fit on every column"
        fit, construct, fixture = True, entry.get("construct") or [], entry.get("fixture")
    values = []
    for c in construct:
        v = _value(c.get("kind"), c.get("value"))
        if v is None:
            return None, "construct value %s of kind %s is not a plain value" % (c.get("param"), c.get("kind"))
        values.append((c["param"], v[0], v[1]))
    fx = (conf.get("fixtures") or {}).get(fixture)
    if not isinstance(fx, dict) or "x" not in fx:
        return None, "fixture %s has no X" % fixture
    rows, cols, xdata = int(fx["rows"]), int(fx["cols"]), list(fx["x"])
    if len(xdata) != rows * cols or not all(_f32_exact(v) for v in xdata):
        return None, "fixture %s's X is not rows x cols values exact in float32" % fixture
    y = None
    methods = {m["name"]: m for m in plan["methods"]}
    # (lane w620c) THE X'S RANK: a fit (or method) X "[n,t,f]" is of rank 3 (SPoC's epochs x channels x times), handed
    # as rows x steps x features in every language (a rank-3 array, or its descriptor, or MOJOLEARN_X_STEPS in C). The
    # fixture's rows x cols is read as rows x 1 x cols (one step, or channel, of cols features, or samples: the entry
    # fit form "epochs" of the C replay, capi_smoke.c `x_flags`), never as the replay's generic rows x cols x 1: MATLAB
    # cannot hold a trailing axis of one (it drops trailing singleton dimensions: size(zeros(12, 3, 1)) is [12 3], a
    # matrix), while an inner axis of one is kept (size(zeros(12, 1, 3)) is [12 1 3]) in every language
    x_steps = 0
    if fit:
        fm = methods.get("fit")
        if fm is None:
            return None, "no fit method"
        ins = {i["name"]: i for i in fm["inputs"]}
        # (lane w620b) an optional X that Python takes by position (the method's "none_positional": UMAP's fit(X=None,
        # y=None, *, graph=None), where a precomputed graph may stand in for X) is given here like a required one:
        # every runner hands X first, by position (Python, Julia, R, MATLAB, the Mojo struct's X-only fit) or as the
        # C call's X (C, C++, Go, Rust, Lean). An optional X taken only by keyword stays a gap.
        x_given = "X" in ins and (not ins["X"]["optional"] or "X" in (fm.get("none_positional") or []))
        commas = _commas_of(ins["X"].get("shape")) if x_given else None
        if commas == 2:
            x_steps = 1
        elif commas != 1 or fit_form != "xy":
            return None, "its fit takes no rank-2 or rank-3 X"
        yi = ins.get("y")
        if yi is not None and not yi["optional"]:
            if yi["class_codes"] or yi["labels"]:
                codes = list(fx.get("y_codes") or [])
                if len(codes) != rows:
                    return None, "fixture %s has no labels" % fixture
                y = ("labels", [int(c) for c in codes])
            else:
                ys = list(fx.get("y") or [])
                if len(ys) != rows or not all(_f32_exact(v) for v in ys):
                    return None, "fixture %s has no float32 targets" % fixture
                y = ("targets", [float(v) for v in ys])
        if any(n not in ("X", "y", "sample_weight") and not i["optional"] for n, i in ins.items()):
            return None, "its fit takes another required input"
    mdtype, mrank = None, None
    if method is not None:
        m = methods.get(method)
        if m is None or m.get("output_form") != "rows" or m.get("output_dtype") not in DENSE:
            return None, "method %s answers no dense rows" % method
        mrank = _rank_of(m.get("output_shape"))
        if mrank is None:
            return None, "method %s's answer %s is not [n] or [n,k]" % (method, m.get("output_shape"))
        if any(i["name"] != "X" and not i["optional"] for i in m["inputs"]):
            return None, "method %s takes another required input than X" % method
        # (lane w620c) the method reads the same X the fit read: of the same rank (a rank-3 fit's transform takes the
        # rank-3 X again); with no fit, its own X's rank decides (the generic X3 form)
        mx = next((i for i in m["inputs"] if i["name"] == "X"), None)
        mcommas = _commas_of(mx.get("shape")) if mx is not None else None
        if mcommas == 2 and not fit:
            x_steps = 1
        if mcommas not in (None, 1, 2) or (mcommas is not None and (mcommas == 2) != (x_steps > 0)):
            return None, "method %s reads X of another rank than the fit's" % method
        mdtype = m["output_dtype"]
    parts = (["state"] if fit else []) + ([method] if method else [])
    if not parts:
        return None, "nothing to digest (no fit and no method)"
    return {"case": name, "kind": "estimator", "family": plan.get("family", ""), "estimator": target,
            "values": values, "fit": fit, "x": (rows, cols, [float(v) for v in xdata]), "x_steps": x_steps, "y": y,
            "method": method, "method_dtype": mdtype, "method_rank": mrank, "parts": parts}, None


def _attribute_case(name, target, attribute, plans):
    """Lane w646b (method parity, item 9): A FITTED ATTRIBUTE READ IN EVERY LANGUAGE, the case kind "attribute" (the
    list's fourth field names the attribute; its own function and kind word, beside lane w632a's function-state kind).
    The model is made and fitted as an estimator case with no method (`_estimator_case`), then the attribute is read by
    name through the core's ONE ATTRIBUTE ANSWER (mojolearn_estimator_present: an array its value under the attribute's
    own name; a composed RESULT one field per Python field name) and each FIELD digested as an answer is (rank 2, the
    language's own array). `attribute_fields` lists the fields read, decided here once: [attribute] for a dense
    attribute, else the composed attribute's dense numeric fields (by their source attributes' dtypes, in the manifest's
    order); a part is "<attribute>" for the attribute's own field and "<attribute>.<field>" for a composed one's."""
    case, why = _estimator_case(name, target, None, plans)
    if case is None:
        return None, why
    if not case["fit"]:
        return None, "its entry fits nothing (a fitted attribute is read after the fit)"
    est = next((e for e in plans["estimators"] if e["name"] == case["estimator"]), None)
    attrs = {a["name"]: a for a in (est or {}).get("attributes") or []}
    a = attrs.get(attribute)
    if a is None:
        return None, "%s has no attribute %s" % (case["estimator"], attribute)
    if a.get("c_pending") or a.get("state") or a.get("none") or a.get("list") or a.get("text"):
        return None, "attribute %s is not one dense array or a composed RESULT" % attribute

    def dense(x):
        dt = x.get("as") or x.get("dtype")
        return dt in DENSE and (x.get("rank") or 0) <= 2 and not x.get("list") and not x.get("text") \
            and not x.get("dtype_from_block") and not x.get("state")

    if a.get("compose"):
        # (its FLOAT fields only: R and MATLAB hold no int64, so an integer field would reach `digest` in another dtype
        # in two languages; a float32 / float64 field is held exactly in all ten)
        fields = [(f, attrs[src]) for f, src in a["compose"]["fields"] if src in attrs and dense(attrs[src])
                  and (attrs[src].get("as") or attrs[src].get("dtype")) in ("F32", "F64")]
        if not fields:
            return None, "composed attribute %s has no dense numeric field" % attribute
        names = [f for f, _src in fields]
        dtypes = [src.get("as") or src.get("dtype") for _f, src in fields]
        parts = ["%s.%s" % (attribute, f) for f in names]
    elif dense(a) and not a.get("result") and not a.get("compose_given"):
        names, parts, dtypes = [attribute], [attribute], [a.get("as") or a.get("dtype")]
    else:
        return None, "attribute %s is not one dense array or a composed RESULT" % attribute
    # (the entry's own call, a verify lane's method, is not made: the case reads the attribute only).
    # `attribute_dtypes`: each field's declared dtype (F32 / F64 / I32 / I64), which a runner whose API holds numbers
    # as float64 (Mojo's NamedOutputs.f64) converts back to exactly, as a function output's (output_array)
    return dict(case, kind="attribute", method=None, method_dtype=None, method_rank=None, attribute=attribute,
                attribute_fields=names, attribute_dtypes=dtypes, parts=["state"] + parts), None


def attribute_part(attribute, field):
    """The printed part of one field of an attribute case (`_attribute_case`): the attribute's own field is the
    attribute, a composed one's "<attribute>.<field>"."""
    return attribute if field == attribute else "%s.%s" % (attribute, field)


def _function_case(name, target, plans):
    fconf = plans.get("function_conformance") or {}
    entry = next((f for f in fconf.get("functions") or [] if f.get("function") == target), None)
    plan = next((f for f in plans["functions"] if f["path"] == target), None)
    if entry is None or plan is None:
        return None, "%s has no function conformance case or no manifest entry" % target
    succeeding = [c for c in entry.get("cases") or [] if not c.get("refusal")]
    if not succeeding:
        return None, "no case of %s succeeds" % target
    outs = [o for o in plan["outputs"] if not o.get("digest")]
    if len(outs) != 1:
        return None, "%s has %d outputs (one is digested here)" % (target, len(outs))
    out = outs[0]
    if not out["name"]:
        return None, "%s's output has no name (each language reads it by its name)" % target
    if out.get("dtype") not in DENSE or out.get("conditional") or out.get("text") or out["nested"] or out["list"] \
            or out.get("sparse"):
        return None, "%s's output %s is not one dense array" % (target, out["name"])
    # (lane w620b) the FIRST SUCCEEDING CASE THAT IS PLAIN: pde.heat's first case gives dx as a tuple and u0 of rank 3,
    # its second is plain (u0 = (0, 1, 0) as float64, D 1, dt 0.1, one step); a function none of whose succeeding
    # cases is plain is a gap with the first case's reason
    first_why = None
    for case in succeeding:
        values, arrays, why = _function_case_inputs(target, plan, case)
        if why is None:
            return {"case": name, "kind": "function", "path": target, "module": plan["module"], "name": plan["name"],
                    "values": values, "arrays": arrays, "output": out["name"] or "value", "output_name": out["name"],
                    "output_dtype": out["dtype"], "parts": [out["name"] or "value"]}, None
        first_why = first_why or why
    return None, first_why


def _function_case_inputs(target, plan, case):
    """(values, arrays, None) of one function conformance case made plain, or (None, None, why)."""
    params = {p["name"]: p for p in plan["params"]}
    given = {v.get("key") for v in case.get("values") or []}
    required = set(plan.get("python_required") or [])
    for p in plan["params"]:
        if (p.get("required") or p["name"] in required) and p["name"] not in given and not p.get("dst_of"):
            return None, None, "%s's value %s is required and the case does not give it" % (target, p["name"])
    values = []
    for v in case.get("values") or []:
        key, kind = v.get("key"), v.get("kind")
        raw = v.get("integer") if kind in ("int", "bool") else v.get("number") if kind == "float" else v.get("text")
        if kind == "float" and raw is None:
            raw = v.get("integer")
        pv = _value(kind, raw)
        if pv is None or key not in params:
            return None, None, "value %s of kind %s is not a plain value of the function" % (key, kind)
        # (lane w620b) a REQUIRED value is passed like every other: by its name, in every language's generated form,
        # read from the generated wrappers: Python a keyword (heat(u0, *, diffusivity, ...); rms_norm_forward(x,
        # weight, eps, ...) takes eps by keyword too), Julia a required keyword (`heat(u0; diffusivity, ...)`), R a
        # named argument, MATLAB a name-value pair ("every one by name"), Go its option (PdeHeatDiffusivity, made for a
        # required value too: plan.check_required_given), and C, C++, Rust, Lean and Mojo the core's call by key
        # (mojolearn_function_call, FunctionTable, call_function, Runtime.function, function_call). Its literal is the
        # same bits in every language (`_value`: a finite float, never -0.0). The gap "a positional value" is gone.
        values.append((key, pv[0], pv[1]))
    planned = {a["name"]: a for a in plan["arrays"]}
    signature = [s["name"] for s in plan["signature"] if s.get("array")]
    arrays = []
    for a in case.get("arrays") or []:
        key, dtype = a.get("key"), a.get("dtype")
        pa = planned.get(key)
        if pa is None or dtype not in DENSE or pa["list"] or pa["named"] or pa["held"] or pa["part_of"] \
                or pa["adapter_filled"] or pa.get("sparse_dtype"):
            return None, None, "array %s (%s) is not one dense array of the function" % (key, dtype)
        rows, cols = int(a.get("rows") or 0), int(a.get("cols") or 0)
        shape = (rows, cols) if cols else (rows,)
        # (lane w620b) a case array whose stated shape is of another rank (pde.heat's (3, 3, 3) field, kept as rows 3 x
        # cols 9) is not handed as rows x cols: that would be another call than the case's
        if a.get("shape") and tuple(int(s) for s in a["shape"]) != shape:
            stated = tuple(int(s) for s in a["shape"])
            count = 1
            for s in stated:  # small-loop(the array's axes)
                count *= s
            if len(stated) != 3 or count != (rows * cols if cols else rows):
                return None, None, "array %s is of shape %s (rank %d), not rows x cols or rank 3" % (
                    key, tuple(a["shape"]), len(a["shape"]))
            # (lane w646: the orchestrator's generator run printed "CROSS_LANGUAGE GAP spectral_conv1d: array x is of
            # shape (1, 1, 2) (rank 3)") a RANK-3 case array is handed in its stated shape, row-major, in every
            # language: each runner's array builder takes rank 3 as lane w620c's rank-3 X does (Python's reshape,
            # Julia's / MATLAB's / R's reversed reshape, Go's Tensor, Rust's ArrayRef and C++'s Input of the extents,
            # Lean's NDArray, C's ranks / shapes words, Mojo's FunctionArray.with_shape)
            shape = stated
        data = list(a.get("data") or [])
        if len(data) != (rows * cols if cols else rows):
            return None, None, "array %s holds %d values, not its shape's" % (key, len(data))
        if dtype == "F32" and not all(_f32_exact(x) for x in data):
            return None, None, "array %s holds a value not exact in float32" % key
        if dtype == "F64" and not all(_finite(x) for x in data):
            return None, None, "array %s holds a value that is not a finite number (or is -0.0)" % key
        if dtype in ("I32", "I64") and not all(isinstance(x, int) or float(x).is_integer() for x in data):
            return None, None, "array %s holds a value that is not an integer" % key
        data = [int(x) for x in data] if dtype in ("I32", "I64") else [float(x) for x in data]
        positional = (not pa["optional"] and not pa["none_positional"]) or key in required
        arrays.append((key, dtype, shape, data, positional))
    keys = {k for k, *_ in arrays}
    for k in signature:
        pa = planned.get(k)
        if pa is not None and ((not pa["optional"] and not pa["none_positional"]) or k in required) and k not in keys:
            return None, None, "the positional array %s is not given by the case" % k
    arrays.sort(key=lambda a: (not a[4], signature.index(a[0]) if a[0] in signature else len(signature)))
    return values, arrays, None


def cases(plans):
    """Every listed case, normalized (module note); a case that cannot be made plain goes to GAPS instead."""
    entries, _families = read_list()
    out = []
    for name, kind, target, method, _why in entries:
        if kind == "estimator":
            case, why = _estimator_case(name, target, method, plans)
        elif kind == "attribute":
            case, why = _attribute_case(name, target, method, plans)
        else:
            case, why = _function_case(name, target, plans)
        if case is None:
            if (name, why) not in GAPS:
                GAPS.append((name, why))
            continue
        out.append(case)
    return out


# ---- the C runner ----------------------------------------------------------------------------------------------------


def c_str(s):
    """A C string literal of `s` (UTF-8; octal escapes, which never swallow a following digit beyond three)."""
    out = ['"']
    for b in s.encode("utf-8"):
        ch = chr(b)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif 32 <= b < 127 and ch != "?":
            out.append(ch)
        else:
            out.append("\\%03o" % b)
    out.append('"')
    return "".join(out)


def c_number(v):
    """A C double literal that reads back as `v` exactly."""
    text = repr(float(v))
    return text if any(ch in text for ch in ".en") else text + ".0"


C_DTYPE = {"F32": ("float", "MOJOLEARN_DTYPE_F32"), "F64": ("double", "MOJOLEARN_DTYPE_F64"),
           "I32": ("int32_t", "MOJOLEARN_DTYPE_I32"), "I64": ("int64_t", "MOJOLEARN_DTYPE_I64")}
C_KIND = {"int": "MOJOLEARN_VALUE_INT", "float": "MOJOLEARN_VALUE_FLOAT", "bool": "MOJOLEARN_VALUE_BOOL",
          "str": "MOJOLEARN_VALUE_TEXT"}


def _c_data(ctype, values, dtype):
    if dtype in ("I32", "I64"):
        items = [("%d" % v) if dtype == "I32" else ("INT64_C(%d)" % v) for v in values]
    else:
        items = [("(float)" + c_number(v)) if dtype == "F32" else c_number(v) for v in values]
    return "{%s}" % ", ".join(items) if items else "{0}"


def _c_values(var, values):
    """The case's named values as the four C tables of mojolearn_estimator_new_named / mojolearn_function_call."""
    n = len(values)
    if not n:
        return ["    const int64_t %s_n = 0;" % var, "    const char *const *%s_keys = NULL;" % var,
                "    const int64_t *%s_kinds = NULL;" % var, "    const double *%s_numbers = NULL;" % var,
                "    const int64_t *%s_integers = NULL;" % var, "    const char *const *%s_texts = NULL;" % var]
    keys = ", ".join(c_str(k) for k, _kind, _v in values)
    kinds = ", ".join(C_KIND[kind] for _k, kind, _v in values)
    numbers = ", ".join(c_number(v) if kind == "float" else ("%d.0" % int(v) if kind in ("int", "bool") else "0.0")
                        for _k, kind, v in values)
    integers = ", ".join(("INT64_C(%d)" % int(v)) if kind in ("int", "bool") else "0" for _k, kind, v in values)
    texts = ", ".join(c_str(v) if kind == "str" else "NULL" for _k, kind, v in values)
    return ["    const int64_t %s_n = %d;" % (var, n),
            "    static const char *const %s_keys[] = {%s};" % (var, keys),
            "    static const int64_t %s_kinds[] = {%s};" % (var, kinds),
            "    static const double %s_numbers[] = {%s};" % (var, numbers),
            "    static const int64_t %s_integers[] = {%s};" % (var, integers),
            "    static const char *const %s_texts[] = {%s};" % (var, texts)]


C_HEAD = r'''#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mojolearn_core.h"

static int64_t cases_run = 0;

/* the calling thread's last refusal, one line (tabs and newlines as spaces) */
static void refusal_text(char *text, int64_t cap) {
    text[0] = '\0';
    mojolearn_core_last_error(text, cap);
    for (char *p = text; *p; ++p)
        if (*p == '\t' || *p == '\n' || *p == '\r') *p = ' ';
}

static void refused(const char *name, const char *part) {
    char text[4096];
    refusal_text(text, (int64_t)sizeof text);
    printf("XLANG\t%s\t%s\tREFUSED\t%s\n", name, part, text[0] ? text : "(no text)");
}

static size_t item_of(int64_t dtype) {
    switch (dtype) {
        case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_I32: return 4;
        case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_I64: return 8;
        case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_TEXT: return 1;
        default: return 0;
    }
}

/* the text of a RESULT field (the JSON text a function answers), malloc'ed; NULL on a refusal */
static char *result_text(int64_t result, const char *field) {
    int64_t rows = 0, cols = 0, dtype = -1;
    if (mojolearn_result_get(result, field, NULL, 0, -1, &rows, &cols, &dtype) != 0) return NULL;
    int64_t bytes = dtype == MOJOLEARN_DTYPE_TEXT ? cols : rows * (cols > 0 ? cols : 1) * (int64_t)item_of(dtype);
    char *text = (char *)calloc((size_t)(bytes > 0 ? bytes : 0) + 1, 1);
    if (text == NULL) return NULL;
    if (bytes > 0 && mojolearn_result_get(result, field, text, bytes, -1, &rows, &cols, &dtype) != 0) {
        free(text);
        return NULL;
    }
    text[bytes] = '\0';
    return text;
}

/* call public function `path` with no value and at most one array ("value"); its "value" text, malloc'ed */
static char *call_text(const char *path, const void *array, int64_t rank, const int64_t *shape, int64_t dtype) {
    int64_t function = -1, n_params = 0, n_arrays = 0, n_outputs = 0, result = 0;
    if (mojolearn_function_find(path, &function) != 0) return NULL;
    if (mojolearn_function_describe(function, &n_params, &n_arrays, &n_outputs, NULL, NULL, NULL) != 0) return NULL;
    double values[16];
    const char *keys[1] = {"value"};
    const void *arrays[1] = {array};
    const int64_t ranks[1] = {rank};
    const int64_t *shapes[1] = {shape};
    const int64_t dtypes[1] = {dtype};
    if (mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, array ? 1 : 0, keys, arrays,
                                ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, values,
                                n_outputs < 16 ? n_outputs : 16, &result) != 0)
        return NULL;
    char *text = result_text(result, "value");
    mojolearn_result_free(result);
    return text;
}

/* the dtype word of an answer this program holds (the verdict compares it across languages) */
static const char *dtype_word(int64_t dtype) {
    switch (dtype) {
        case MOJOLEARN_DTYPE_F32: return "F32";
        case MOJOLEARN_DTYPE_F64: return "F64";
        case MOJOLEARN_DTYPE_I32: return "I32";
        case MOJOLEARN_DTYPE_I64: return "I64";
        default: return "OTHER";
    }
}

/* THE DIGEST of one answer: the core's public function `digest` of the array, ONE call; printed as one line with the
 * dtype and the rows x cols of the array handed over (rank 2: shape[0] x shape[1]) */
static void print_digest(const char *name, const char *part, const void *data, int64_t rank, const int64_t *shape,
                         int64_t dtype) {
    char *text = call_text("digest", data, rank, shape, dtype);
    if (text == NULL) {
        refused(name, part);
        return;
    }
    printf("XLANG\t%s\t%s\t%s\t%s\t%lldx%lld\n", name, part, text, dtype_word(dtype), (long long)shape[0],
           (long long)shape[1]);
    free(text);
}

/* an estimator case: made by name with its values, fitted on X (and y), its fitted digest, then its method. `steps`
 * 0: X is rows x cols; t > 0: X is of rank 3, rows x t x (cols / t), passed as rows x cols with MOJOLEARN_X_STEPS(t)
 * in every call's flags (the sizing ask, the fit and the call), as the conformance replay passes it */
static void estimator_case(const char *name, const char *estimator, int64_t n, const char *const *keys,
                           const int64_t *kinds, const double *numbers, const int64_t *integers,
                           const char *const *texts, int fit, const float *x, int64_t rows, int64_t cols,
                           int64_t steps, const void *y, int64_t y_dtype, int64_t classes, const char *method,
                           const char *attribute, int64_t n_fields, const char *const *fields,
                           const char *const *parts) {
    int64_t family = 0, state = 0;
    const int64_t x_flags = steps > 0 ? MOJOLEARN_X_STEPS(steps) : 0;
    ++cases_run;
    const char *first = fit ? "state" : method;
    if (mojolearn_estimator_new_named(estimator, n, keys, kinds, numbers, integers, texts, NULL, &family, &state) != 0) {
        refused(name, first);
        return;
    }
    if (fit) {
        if (mojolearn_member_fit(family, state, x, rows, cols, MOJOLEARN_DTYPE_F32, y, y ? rows : 0, y ? 1 : 0,
                                 y ? y_dtype : 0, NULL, 0, 0, classes, x_flags, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                                 NULL, NULL, NULL) != 0) {
            refused(name, "state");
            mojolearn_member_free(family, state);
            return;
        }
        char digest[96];
        int64_t length = 0;
        memset(digest, 0, sizeof digest);
        if (mojolearn_member_digest(family, state, digest, (int64_t)sizeof digest, &length) != 0)
            refused(name, "state");
        else
            printf("XLANG\t%s\tstate\t%s\n", name, digest);
    }
    if (method != NULL) {
        int64_t op = 0, query = -1, said = -1, out_rows = 0, out_cols = 0, dtype = -1;
        if (mojolearn_estimator_method(estimator, method, 0, NULL, 0, NULL, &op, NULL, NULL, NULL, &said, NULL,
                                       &query) != 0
            || mojolearn_member_outputs(family, state, op, (query >= 0 ? query + 1 : 0) | x_flags, rows, cols, y ? 1 : 0,
                                        &out_rows, &out_cols, &dtype) != 0) {
            refused(name, method);
            mojolearn_member_free(family, state);
            return;
        }
        if (dtype < 0) dtype = said;
        if (out_rows < 1 || out_cols < 1) {
            /* (audit w620a) a zero-width or unsized answer is no buffer size: never allocated, refused in words */
            printf("XLANG\t%s\t%s\tREFUSED\tthe answer is sized %lld x %lld (no rows x cols array to digest)\n", name,
                   method, (long long)out_rows, (long long)out_cols);
            mojolearn_member_free(family, state);
            return;
        }
        size_t item = item_of(dtype);
        void *answer = calloc((size_t)(out_rows * out_cols > 0 ? out_rows * out_cols : 1), item ? item : 1);
        if (answer == NULL || mojolearn_member_call(family, state, op, x, rows, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                                    NULL, 0, 0, answer, out_rows, out_cols, dtype,
                                                    (query >= 0 ? query + 1 : 0) | x_flags, NULL) != 0) {
            refused(name, method);
        } else {
            /* THE ANSWER'S FORM (every language's rule): rank 2, rows x cols (a vector n x 1) */
            int64_t shape[2] = {out_rows, out_cols};
            print_digest(name, method, answer, 2, shape, dtype);
        }
        free(answer);
    }
    if (attribute != NULL) {
        /* lane w646b (the attribute kind): the attribute read by name, the core's ONE attribute answer
           (mojolearn_estimator_present), each listed field digested in the answer's form (rank 2) */
        int64_t result = 0;
        if (mojolearn_estimator_present(state, attribute, &result) != 0) {
            refused(name, parts[0]);
        } else {
            for (int64_t f = 0; f < n_fields; ++f) {  /* small-loop(the attribute's listed fields) */
                int64_t rank = 0, shape[8] = {0}, frows = 0, fcols = 0, dtype = -1;
                if (mojolearn_result_shape(result, fields[f], &rank, shape) != 0
                    || mojolearn_result_get(result, fields[f], NULL, 0, -1, &frows, &fcols, &dtype) != 0 || rank > 2) {
                    refused(name, parts[f]);
                    continue;
                }
                int64_t count = 1;
                for (int64_t k = 0; k < rank; ++k) count *= shape[k];
                const int64_t form[2] = {rank == 0 ? 1 : shape[0], rank == 2 ? shape[1] : 1};
                size_t item = item_of(dtype);
                void *data = calloc((size_t)(count > 0 ? count : 1), item ? item : 1);
                if (data == NULL
                    || mojolearn_result_get(result, fields[f], data, count * (int64_t)item, -1, &frows, &fcols,
                                            &dtype) != 0)
                    refused(name, parts[f]);
                else
                    print_digest(name, parts[f], data, 2, form, dtype);
                free(data);
            }
            mojolearn_result_free(result);
        }
    }
    mojolearn_member_free(family, state);
}

/* a function case: called with its values and arrays, its one output read from the RESULT and digested */
static void function_case(const char *name, const char *path, const char *output, int64_t n, const char *const *keys,
                          const int64_t *kinds, const double *numbers, const int64_t *integers,
                          const char *const *texts, int64_t n_arrays, const char *const *array_keys,
                          const void *const *arrays, const int64_t *ranks, const int64_t *const *shapes,
                          const int64_t *dtypes) {
    int64_t function = -1, n_params = 0, n_in = 0, n_outputs = 0, result = 0;
    ++cases_run;
    double values[16];
    if (mojolearn_function_find(path, &function) != 0
        || mojolearn_function_describe(function, &n_params, &n_in, &n_outputs, NULL, NULL, NULL) != 0
        || mojolearn_function_call(function, n, keys, kinds, numbers, integers, texts, NULL, NULL, n_arrays, array_keys,
                                   arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, values,
                                   n_outputs < 16 ? n_outputs : 16, &result) != 0) {
        refused(name, output);
        return;
    }
    int64_t rank = 0, shape[8] = {0}, rows = 0, cols = 0, dtype = -1;
    if (mojolearn_result_shape(result, output, &rank, shape) != 0
        || mojolearn_result_get(result, output, NULL, 0, -1, &rows, &cols, &dtype) != 0) {
        refused(name, output);
        mojolearn_result_free(result);
        return;
    }
    if (rank > 2) {
        printf("XLANG\t%s\t%s\tREFUSED\tthe output is of rank %lld (the test digests rank 2 at most)\n", name, output,
               (long long)rank);
        mojolearn_result_free(result);
        return;
    }
    int64_t count = 1;
    for (int64_t k = 0; k < rank; ++k) count *= shape[k];
    /* THE ANSWER'S FORM (every language's rule): rank 2 (a vector n x 1, a number 1 x 1) */
    const int64_t form[2] = {rank == 0 ? 1 : shape[0], rank == 2 ? shape[1] : 1};
    size_t item = item_of(dtype);
    void *data = calloc((size_t)(count > 0 ? count : 1), item ? item : 1);
    if (data == NULL || mojolearn_result_get(result, output, data, count * (int64_t)item, -1, &rows, &cols, &dtype) != 0)
        refused(name, output);
    else
        print_digest(name, output, data, 2, form, dtype);
    free(data);
    mojolearn_result_free(result);
}
'''


def _c_estimator(case, k):
    out = ["    /* %s: %s */" % (case["case"], case["estimator"])]
    out += _c_values("v%d" % k, case["values"])
    rows, cols, xdata = case["x"]
    out.append("    static const float x%d[] = %s;" % (k, _c_data("float", xdata, "F32")))
    y, y_dtype, classes = "NULL", "0", "0"
    if case["y"] is not None:
        form, data = case["y"]
        if form == "labels":
            out.append("    static const int32_t y%d[] = %s;" % (k, _c_data("int32_t", data, "I32")))
            y_dtype, classes = "MOJOLEARN_DTYPE_I32", "MOJOLEARN_CLASSES_GIVEN"
        else:
            out.append("    static const float y%d[] = %s;" % (k, _c_data("float", data, "F32")))
            # (audit w620a) the targets AS GIVEN too, MOJOLEARN_CLASSES_GIVEN, the word every adapter's fit sends with
            # any y (python_capi _runtime "y AS THE CALLER HOLDS IT", mojo_template data_args): was 0, another route
            # than the nine adapters' for the same y
            y_dtype, classes = "MOJOLEARN_DTYPE_F32", "MOJOLEARN_CLASSES_GIVEN"
        y = "y%d" % k
    # (lane w646b: an attribute case reads the attribute by name after the fit, its listed fields and their parts)
    attribute, fields = case.get("attribute"), case.get("attribute_fields") or []
    if attribute:
        out.append("    static const char *const f%d[] = {%s};" % (k, ", ".join(c_str(f) for f in fields)))
        out.append("    static const char *const p%d[] = {%s};" % (
            k, ", ".join(c_str(attribute_part(attribute, f)) for f in fields)))
    out.append("    estimator_case(%s, %s, v%d_n, v%d_keys, v%d_kinds, v%d_numbers, v%d_integers, v%d_texts, %d, x%d, %d, "
               "%d, %d, %s, %s, %s, %s, %s, %d, %s, %s);" % (
                   c_str(case["case"]), c_str(case["estimator"]), k, k, k, k, k, k, 1 if case["fit"] else 0, k, rows,
                   cols, case.get("x_steps", 0), y, y_dtype, classes,
                   c_str(case["method"]) if case["method"] else "NULL",
                   c_str(attribute) if attribute else "NULL", len(fields), "f%d" % k if attribute else "NULL",
                   "p%d" % k if attribute else "NULL"))
    return ["    {"] + ["    " + line for line in out] + ["    }"]


def _c_function(case, k):
    out = ["    /* %s: %s */" % (case["case"], case["path"])]
    out += _c_values("v%d" % k, case["values"])
    names, ptrs, ranks, shapes, dtypes = [], [], [], [], []
    for j, (key, dtype, shape, data, _pos) in enumerate(case["arrays"]):
        ctype, word = C_DTYPE[dtype]
        out.append("    static const %s a%d_%d[] = %s;" % (ctype, k, j, _c_data(ctype, data, dtype)))
        out.append("    static const int64_t s%d_%d[] = {%s};" % (k, j, ", ".join(str(s) for s in shape)))
        names.append(c_str(key))
        ptrs.append("a%d_%d" % (k, j))
        ranks.append(str(len(shape)))
        shapes.append("s%d_%d" % (k, j))
        dtypes.append(word)
    n = len(names)
    if n:
        out += ["    static const char *const k%d[] = {%s};" % (k, ", ".join(names)),
                "    const void *const p%d[] = {%s};" % (k, ", ".join(ptrs)),
                "    static const int64_t r%d[] = {%s};" % (k, ", ".join(ranks)),
                "    const int64_t *const h%d[] = {%s};" % (k, ", ".join(shapes)),
                "    static const int64_t d%d[] = {%s};" % (k, ", ".join(dtypes))]
        tables = "k%d, p%d, r%d, h%d, d%d" % (k, k, k, k, k)
    else:
        tables = "NULL, NULL, NULL, NULL, NULL"
    out.append("    function_case(%s, %s, %s, v%d_n, v%d_keys, v%d_kinds, v%d_numbers, v%d_integers, v%d_texts, %d, %s);" % (
        c_str(case["case"]), c_str(case["path"]), c_str(case["output_name"]), k, k, k, k, k, k, n, tables))
    return ["    {"] + ["    " + line for line in out] + ["    }"]


def render_c(normalized):
    """src/capi/tests/cross_language/cross_language.c: the C language's case runner (calls only: AGENTS.md "What any C file
    may do"), built by tools/ops/install_checks.sh's c unit against the release's native archive."""
    out = ["/* SPDX-License-Identifier: Apache-2.0", " * GENERATED by tools/ops/gen_adapters.py --lang cross_language "
           "from tools/ops/cross_language_cases.txt (tools/ops/adapter_templates/cross_language.py); do not edit", " *"]
    out += [" * " + line for line in NOTICE]
    out += [" *",
            " * THE C CASE RUNNER of the cross-language identity test: every case of tools/ops/cross_language_cases.txt",
            " * through the exported C functions only (made by name, fitted, called, digested by the core). Its output",
            " * lines: tools/ops/adapter_templates/cross_language.py. Serial by nature: one case after another over one",
            " * library load (the test's units are the languages and the devices, run side by side). */", ""]
    out += C_HEAD.split("\n")
    out += ["int main(void) {",
            "    /* the library this program loaded: runtime_report's JSON (version, vendor, schema hash) */",
            "    char *report = call_text(\"runtime_report\", NULL, 0, NULL, 0);",
            "    if (report == NULL) {", "        refused(\"runtime_report\", \"report\");", "        return 1;", "    }",
            "    printf(\"INSTALL_CHECK report %s\\n\", report);", "    free(report);"]
    for k, case in enumerate(normalized):
        # (lane w646b: an attribute case is the estimator case with the attribute read after its fit)
        out += _c_estimator(case, k) if case["kind"] in ("estimator", "attribute") else _c_function(case, k)
    out += ["    printf(\"XLANG_END\\t%lld\\n\", (long long)cases_run);", "    return 0;", "}", ""]
    return "\n".join(out)


def render(manifest, conformance, function_conformance=None):
    """The C runner (the other nine are their templates'). The manifest is read once (plan.build_plans)."""
    plan.manifest_facts_check(manifest)
    plans = plan.build_plans(manifest, conformance, function_conformance)
    return {RUNNERS["c"]: render_c(cases(plans))}
