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
    ("targets", [floats]) (float32, 1-D), "x_array" and "y_array" (None without a y): the same two as (dtype, shape,
    [values]), a rank-3 X in its three extents, "method": name or None, "method_dtype", "method_rank" (1 or 2: the answer's
    declared shape "[n]" or "[n,k]"), "parts": the parts printed, in order ("state" when fitted, then the method)}
  function: {"case", "kind": "function", "path", "module", "name", "values": [(key, kind, value)], "arrays": [(key,
    dtype, shape, [values], positional)] (positional arrays first, in the signature's order), "output" (its one
    output's name), "output_dtype" (the manifest's; for an output whose dtype the call decides, "entry", the one its
    case states: `_entry_dtype`, lane w658), "parts": [output]}

WHAT EVERY RUNNER PRINTS (stdout; tools/ops/cross_language_verdict.py reads it), one line each:
  INSTALL_CHECK report <runtime_report's JSON>     the library it loaded (version, vendor, schema hash)
  XLANG<TAB><case><TAB>state<TAB><the core's fitted digest>
  XLANG<TAB><case><TAB><part><TAB><the digest text><TAB><dtype><TAB><rows>x<cols>[<TAB>held=<dtype>]
  XLANG<TAB><case><TAB><part><TAB>REFUSED<TAB><the error's text, one line>
  XLANG<TAB><case><TAB><part><TAB>NOT_APPLICABLE<TAB><why>   (lane w691) a case the case list declares the language
                                                   omits (`not_applicable`), printed in place of its call; the case
                                                   counts as run
  XLANG_END<TAB><the number of cases run>
The digest text is the core's answer as the language holds it (the function `digest` answers JSON text: the 64 hex
digits, possibly in JSON quotes); the verdict takes the 64 hex digits and nothing else. An answer's line (every part
but `state`) also names the dtype word (F32, F64, I32, I64; TEXT for a list of str, lane w669, rows x cols its count
x 1) and the rows x cols of the array the language handed to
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
import json
import math
import os
import struct

from adapter_templates import plan

LANG = "cross_language"
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CASES_FILE = os.path.join(_ROOT, "tools", "ops", "cross_language_cases.txt")
#: (audit w632a) the catalog the import state case reads its packaged model's input and output from
CATALOG_FILE = os.path.join(_ROOT, "src", "transformer", "model_catalog.json")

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

#: (lane w651) the highest rank of a case array: the core's array descriptor's (capi MOJOLEARN rank words, 8; the
#: Mojo API's FunctionArray.with_shape takes 3 .. 8)
ARRAY_RANK_MAX = 8

VALUE_KINDS = ("int", "float", "str", "bool")
DENSE = ("F32", "F64", "I32", "I64")


def notice(mark):
    """The notice as comment lines of a language whose line comment is `mark`."""
    rule = mark + " " + "=" * 108
    return [rule] + ["%s %s" % (mark, line) for line in NOTICE] + [rule]


def heading(mark, language, package="package"):
    """The notice, then what the case runner of `language` is, as comment lines; `package`: what the language installs."""
    return notice(mark) + [
        mark, "%s The %s case runner of the cross-language identity test (docs/verification/CROSS_LANGUAGE_ONCE.md):" % (
            mark, language),
        "%s every case of tools/ops/cross_language_cases.txt through the installed %s; one line per digest." % (mark, package),
        "%s Serial by nature: one case after another over one library load." % mark]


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
            if kind == "not_applicable":
                continue  # (lane w691: a language's declared omission of a case, `not_applicable` reads them)
            if kind == "family":
                if target in families:
                    raise ValueError("%s:%d: family %s is named twice" % (path, n, target))
                families[target] = why
                continue
            if kind not in ("estimator", "function", "attribute", "state", "dlpack"):
                raise ValueError("%s:%d: kind %r is not estimator, function, attribute, state, dlpack, "
                                 "not_applicable or family" % (path, n, kind))
            if kind == "state" and target not in STATE_FORMS:
                raise ValueError("%s:%d: a state case's target is %s, not %r" % (
                    path, n, " or ".join(sorted(STATE_FORMS)), target))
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
    xdata = [float(v) for v in xdata]
    return {"case": name, "kind": "estimator", "family": plan.get("family", ""), "estimator": target,
            "values": values, "fit": fit, "x": (rows, cols, xdata), "x_steps": x_steps, "y": y,
            # X and y as arrays, (dtype, shape, data) as a function case's (y None: none given)
            "x_array": ("F32", (rows, x_steps, cols // x_steps) if x_steps else (rows, cols), xdata),
            "y_array": ("I32" if y[0] == "labels" else "F32", (len(y[1]),), y[1]) if y is not None else None,
            "method": method, "method_dtype": mdtype, "method_rank": mrank, "parts": parts}, None


def _attribute_case(name, target, attribute, plans):
    """Lane w646b (method parity, item 9): A FITTED ATTRIBUTE READ IN EVERY LANGUAGE, the case kind "attribute" (the
    list's fourth field names the attribute; its own function and kind word, beside lane w632a's function-state kind).
    The model is made and fitted as an estimator case with no method (`_estimator_case`), then the attribute is read by
    name through the core's ONE ATTRIBUTE ANSWER (mojolearn_estimator_present: an array its value under the attribute's
    own name; a composed RESULT one field per Python field name) and each FIELD digested as an answer is (rank 2, the
    language's own array). `attribute_rows` lists the fields read, (field, part, dtype), decided here once:
    [attribute] for a dense attribute, else the composed attribute's dense numeric fields (by their source attributes'
    dtypes, in the manifest's order); a part is "<attribute>" for the attribute's own field and "<attribute>.<field>" for
    a composed one's."""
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
    # The dtype: the field's declared one (F32 / F64 / I32 / I64), which a runner whose API holds numbers
    # as float64 (Mojo's NamedOutputs.f64) converts back to exactly, as a function output's (output_array)
    return dict(case, kind="attribute", method=None, method_dtype=None, method_rank=None, attribute=attribute,
                attribute_rows=list(zip(names, parts, dtypes)), parts=["state"] + parts), None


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
    # (lane w658: the orchestrator's generator run printed "CROSS_LANGUAGE GAP cumsum: cumsum's output result is not
    # one dense array": lane w653 gave cumsum / cumprod numpy's result dtypes, the manifest output {"name": "result",
    # "dtype": "entry", "entry": true}) AN OUTPUT WHOSE DTYPE THE CALL DECIDES (the manifest's dtype "entry": the entry
    # answers it in the dtype the call's arrays and values give, as numpy's cumsum) is one dense array too: its dtype
    # for THIS call is the one its case states (`_entry_dtype`), which the C replay of the same case checks against the
    # core. Every runner reports the dtype word of the array its language received (rule 5b of the verdict: the ten
    # must agree); the case's dtype is what a runner whose API holds a function's numbers as float64 (Mojo's
    # FunctionOutputs, R's doubles) retypes back to exactly, as it does for a schema-stated dtype.
    entry_dtype = out.get("dtype") == "entry"
    # (an output the entry itself leaves out of some calls, "entry_omits": cumsum's, whose answer is the caller's own
    # array when out= is given, is there in every call whose case states it: the cases below)
    omitted = bool(out.get("entry_omits"))
    if (out.get("dtype") not in DENSE and not entry_dtype) or (out.get("conditional") and not omitted) \
            or out.get("text") or out["nested"] or out["list"] or out.get("sparse"):
        return None, "%s's output %s is not one dense array" % (target, out["name"])
    # (lane w620b) the FIRST SUCCEEDING CASE THAT IS PLAIN: pde.heat's first case gives dx as a tuple and u0 of rank 3,
    # its second is plain (u0 = (0, 1, 0) as float64, D 1, dt 0.1, one step); a function none of whose succeeding
    # cases is plain is a gap with the first case's reason
    first_why = None
    for case in succeeding:
        values, arrays, why = _function_case_inputs(target, plan, case)
        dtype = out["dtype"]
        if why is None and omitted and not any(x.get("name") == out["name"] for x in case.get("expect") or []):
            why = "%s's output %s is not stated by its case, and the entry leaves it out of some calls" % (target, out["name"])
        if why is None and entry_dtype:
            dtype, why = _entry_dtype(target, out["name"], case)
        if why is None:
            return {"case": name, "kind": "function", "path": target, "module": plan["module"], "name": plan["name"],
                    "values": values, "arrays": arrays, "output": out["name"] or "value", "output_name": out["name"],
                    "output_dtype": dtype, "parts": [out["name"] or "value"]}, None
        first_why = first_why or why
    return None, first_why


def _entry_dtype(target, output, case):
    """(lane w658) (dtype, None) of an output whose dtype the call decides (the manifest's dtype "entry"), for one
    function case: the dtype word (F32 / F64 / I32 / I64) the case's expectation of that output states, or (None, why)
    when it states none of them (the case is then not used: the next succeeding case is tried)."""
    stated = next((x.get("dtype") for x in case.get("expect") or [] if x.get("name") == output), None)
    if stated not in DENSE:
        return None, "%s's output %s takes its dtype from the call (\"entry\") and its case states none of %s (%r)" % (
            target, output, " / ".join(DENSE), stated)
    return stated, None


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
    # (with an array that a typed language gives by name, plan.numbers_named: the same case is taken in every language)
    planned = {a["name"]: a for a in plan["arrays"] + [p["array_form"] for p in plan["params"] if p.get("array_form")]}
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
            # (lane w651: the orchestrator's generator run printed "CROSS_LANGUAGE GAP spectral_conv1d: array weight is
            # of shape (1, 1, 1, 2) (rank 4)") an array of ANY rank 1 .. ARRAY_RANK_MAX in its stated shape, by the ONE
            # mechanism of the rank-3 form below: row-major logical order, each runner's builder of the stated extents
            # (the column-major languages, Julia, R and MATLAB, fill the reversed extents and reverse the axes)
            if not 1 <= len(stated) <= ARRAY_RANK_MAX or count != (rows * cols if cols else rows):
                return None, None, "array %s is of shape %s (rank %d), not a rank 1 .. %d shape of its %d values" % (
                    key, tuple(a["shape"]), len(a["shape"]), ARRAY_RANK_MAX, rows * cols if cols else rows)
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


#: (audit w632a) THE STATE CASES: a state a function returns, then a method on it, in every language's own form of that
#: function (its model object: Python's, Julia's, R's; Go's *SingleCellData; C++'s mojolearn::SingleCellData; Rust's
#: SingleCellData; Lean's; MATLAB's; Mojo's SingleCellData(wrapped=...)). Each form is the calls of its target:
#:   h5ad    SingleCellData(), then set(slot, key, data) of each of STATE_ELEMENTS (X float32, obsm['X_pca']
#:           float64, layers['counts'] float32: lane w651, was X alone), ONE WORKFLOW STEP run by the core on it
#:           (lane w657a: adapters.single_cell.run(STATE_STEP, STATE_STEP_ARGUMENTS, it)), write_h5ad(<the runner's own temporary
#:           directory>/xlang_round_trip.h5ad, it), read_h5ad(that path) -> the container read back, and get(slot, key)'s
#:           `data` of each element digested (its part: `state_part`): the writer's and the reader's round trip of
#:           two dtypes and three slots, through the model a function returns
#:   import, import_mobilenet, import_bert (lane w705b: IMPORTED)  import_model(<the packaged file>) (the catalog's
#:           import line: the file found by the library in its models directory) -> the program, its run(<its inputs,
#:           each under its catalog name: a float32 one of the model's input shape, every element `fill`, or the
#:           integers given>) and one output (its item of the run's per-output list `outputs`) digested (part: the
#:           catalog's output name)
#: Every element is ONE row (n_obs 1), an import's input ONE value everywhere or ONE row, so every language's layout (row- or
#: column-major) holds the same bytes: no reshape, no transpose in any runner. (lane w669, task L2 (B)) ONE TEXT
#: ELEMENT: var['gene_name'], a list of str of n_vars (6) values (an obs column would hold n_obs, one value: no list),
#: set as each language's own list of str (the TEXT array every adapter packs one in), read back by get as that
#: language's list of str, and handed to `digest` as that list (the core's text digest: core/runtime_digest_value.mojo
#: `runtime_digest_texts`, the same as Python's digest of the list), its answer line "TEXT" and "<count>x1"; dtype "TEXT"
#: and rows x cols (count, 1) in its tuple. A categorical's codes (a rank-1 array MATLAB holds as a column matrix, another
#: rank) are judged at the C interface by the verify lanes identity.h5ad-write.* (core/schema/verify_lanes.d/
#: h5ad_write.json) and identity.single-cell-data.text-list. What each case needs of the manifest (its
#: functions, its classes and their methods) is checked here; a case whose needs are not served is a GAP with the
#: reason.
STATE_FORMS = {
    "h5ad": {"functions": {"adapters.h5ad.write_h5ad": None, "adapters.h5ad.read_h5ad": "SingleCellData",
                           "adapters.single_cell.run": None},
             "methods": {"SingleCellData": ("set", "get")}},
    "import": {"functions": {"import_model": "ImportedProgram"}, "methods": {"ImportedProgram": ("run",)}},
}
#: (lane w705b) THE IMPORTED MODELS, one state case each: target -> (the packaged file, the output digested by its catalog
#: name, {input name: its literal row} for the inputs that are not the constant fill). The three models the package
#: ships (src/transformer/model_catalog.json "package"), one case form for all: a model of ANY number of inputs of any
#: rank and several outputs. BERT-Tiny is a published Hugging Face checkpoint (google/bert_uncased_L-2_H-128_A-2)
#: exported to ONNX; its token ids and its attention mask are those of the catalog's check input (and of the verify test
#: identity.models-catalog.bert-tiny-run), its pooled output (rank 2, one row) the last word of the whole network: the
#: pooler reads the last hidden state. An integer row reaches the core in the language's own integers (R's are 32-bit).
STATE_FILL = 0.5
IMPORTED = {
    "import": ("mnist-12-opset13.onnx", "Plus214_Output_0", {}),
    "import_mobilenet": ("mobilenet_v3_small.onnx", "addmm_1", {}),
    "import_bert": ("bert_tiny.onnx", "pooler_output", {
        "input_ids": [101, 1996, 2168, 9017, 2006, 2296, 2051, 1998, 3086, 1010, 1012, 102, 0, 0, 0, 0],
        "attention_mask": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]}),
}
STATE_FORMS.update({target: STATE_FORMS["import"] for target in IMPORTED})
#: (lane w651) the h5ad case's elements, in the order they are set and read: (slot, key, dtype, rows, cols, values);
#: X first (it fixes n_obs 1 and n_vars 6), then the slots whose shape it checks
STATE_ELEMENTS = (
    ("X", "", "F32", 1, 6, [1.0, 2.5, -3.0, 4.0, 0.0, 6.25]),
    ("obsm", "X_pca", "F64", 1, 2, [0.5, -1.5]),
    ("layers", "counts", "F32", 1, 6, [1.0, 0.0, 2.0, 0.0, 3.0, 0.0]),
    # (lane w669) the text element: var's column of n_vars (6) str values, an empty one among them (all distinct, so
    # write_h5ad's convert_strings_to_categoricals leaves it text); rows x cols its count x 1
    ("var", "gene_name", "TEXT", 6, 1, ["a", "bb", "", "ccc", "dddd", "eeeee"]),
    # (lane w675, item 2) a text element of ONE value: obs's column of n_obs (1) str values. A language that cannot
    # tell one string from a list of one (R: "a" and c("a") are the same value) must still digest it as the list of
    # one (R's runner: as.array); this row catches the language that digests it as a single string
    ("obs", "label", "TEXT", 1, 1, ["only"]),
)
#: (lane w669) the dtype word of the state element that is a list of str (STATE_ELEMENTS; its answer line's dtype)
TEXT_DTYPE = "TEXT"
STATE_FILE = "xlang_round_trip.h5ad"
#: (lane w657a) the h5ad case's ONE WORKFLOW STEP, run by the core between the sets and the write in every language:
#: adapters.single_cell.run(STATE_STEP, STATE_STEP_ARGUMENTS, the container). Scanpy's pp.normalize_total on
#: layers['counts'] (its one cell sums to 6; target_sum 12 doubles it: [2, 0, 4, 0, 6, 0], exact in float32), so the
#: digested layers.counts part is the step's answer, read back through the file
STATE_STEP = "pp.normalize_total"
STATE_STEP_ARGUMENTS = '{"target_sum": 12.0, "layer": "counts"}'


def _state_case(name, target, plans):
    form = STATE_FORMS[target]
    functions = {f["path"]: f for f in plans["functions"]}
    estimators = {e["name"]: e for e in plans["estimators"]}
    for path, cls in form["functions"].items():
        f = functions.get(path)
        if f is None:
            return None, "the manifest serves no function %s" % path
        if cls is not None:
            outs = f.get("outputs") or []
            if len(outs) != 1 or outs[0].get("kind") != "state" or outs[0].get("kind_name") != cls:
                return None, "%s does not answer ONE new %s" % (path, cls)
    for cls, methods in form["methods"].items():
        e = estimators.get(cls)
        if e is None:
            return None, "the manifest serves no class %s" % cls
        have = {m["name"] for m in e["methods"]}
        if any(m not in have for m in methods):
            return None, "%s has no method %s" % (cls, ", ".join(m for m in methods if m not in have))
    case = {"case": name, "kind": "state", "form": target}
    if target == "h5ad":
        # (lane w651) the get's output read back (its `data`) and its position among get's outputs (MATLAB answers
        # them in order), from the manifest, never typed in a runner
        get = next(m for m in estimators["SingleCellData"]["methods"] if m["name"] == "get")
        outs = [o.get("name") for o in get.get("outputs") or []]
        if "data" not in outs:
            return None, "SingleCellData.get answers no data"
        elements = [(slot, key, dtype, rows, cols, list(data), state_part(slot, key))
                    for slot, key, dtype, rows, cols, data in STATE_ELEMENTS]
        case.update({"elements": elements, "file": STATE_FILE, "get_output": "data",
                     "get_position": outs.index("data"), "get_count": len(outs),
                     "parts": [e[6] for e in elements],
                     # (lane w657a) the workflow step between the sets and the write (STATE_STEP)
                     "step": {"function": STATE_STEP, "arguments": STATE_STEP_ARGUMENTS}})
    else:
        # the catalog's own record of the packaged file (its input's shape and dtype, its output's name): read, never
        # typed here
        with open(CATALOG_FILE, encoding="utf-8") as fh:
            catalog = json.load(fh)
        entries = catalog.get("models") if isinstance(catalog, dict) else catalog
        source, output, given = IMPORTED[target]
        entry = next((m for m in entries or [] if isinstance(m, dict)
                      and (m.get("package") or {}).get("file") == source), None)
        if entry is None or not entry.get("inputs") or not entry.get("outputs"):
            return None, "the catalog holds no packaged %s with its inputs and outputs" % source
        # (lane w705b) every input of the model, in the catalog's order, under its catalog name: (name, dtype, shape,
        # literal data or None for a float32 array of STATE_FILL everywhere)
        inputs = []
        for x in entry["inputs"]:
            key, shape = x.get("name"), x.get("shape") or []
            dtype = {"float32": "F32", "int64": "I64"}.get(x.get("dtype"))
            if not key or dtype is None or not shape or not all(isinstance(s, int) and s > 0 for s in shape):
                return None, "the catalog's %s input %s has no name, no float32 / int64 dtype or no stated shape" % (
                    source, key)
            data = given.get(key)
            if data is None and dtype != "F32":
                return None, "the integer input %s of %s has no values here" % (key, source)
            if data is not None and (len(shape) != 2 or shape[0] != 1 or len(data) != shape[1]):
                # (one row: the same bytes in a row-major and a column-major language)
                return None, "the values given for %s of %s are not its one row" % (key, source)
            inputs.append((str(key), dtype, [int(s) for s in shape], data))
        # the digested output by name: its place in the run's list, of rank 2 (THE ANSWER'S FORM)
        index = next((k for k, y in enumerate(entry["outputs"]) if y.get("name") == output), None)
        if index is None or len(entry["outputs"][index].get("shape") or []) != 2:
            return None, "the catalog's %s has no output %s of rank 2" % (source, output)
        # (lane w651) the run's answer: its per-output output (manifest "per_output": the core's list `outputs` of
        # "outputs.<k>", core/member_result.mojo member_result_per_output_list), whose item `index` is the output
        # digested; the inputs given under the catalog's input names (run takes its inputs by name or in order)
        run = next(m for m in estimators["ImportedProgram"]["methods"] if m["name"] == "run")
        listed = [o for o in run.get("outputs") or [] if o.get("per_output")]
        if len(listed) != 1:
            return None, "ImportedProgram.run answers no one per-output list"
        case.update({"form": "import", "source": source, "inputs": inputs, "fill": STATE_FILL, "index": index,
                     "list": str(listed[0]["name"]), "output": output, "parts": [output]})
    return case, None


def input_count(shape):
    """(lane w705b) The elements of one imported model's input."""
    n = 1
    for s in shape:  # small-loop(the input's axes)
        n *= s
    return n


def state_part(slot, key):
    """(lane w651) The printed part of one h5ad element: its slot, and its key after a dot when it has one."""
    return slot if not key else "%s.%s" % (slot, key)


def state_cases(plans):
    """(audit w632a) Every listed STATE case, normalized (STATE_FORMS); one whose needs the manifest does not serve goes
    to GAPS. Kept apart from `cases` (the estimator and function cases), which each runner reads as before."""
    entries, _families = read_list()
    out = []
    for name, kind, target, _method, _why in entries:
        if kind != "state":
            continue
        case, why = _state_case(name, target, plans)
        if case is None:
            if (name, why) not in GAPS:
                GAPS.append((name, why))
            continue
        out.append(case)
    return out


def not_applicable(path=CASES_FILE):
    """(lane w691) {(language, case): why} of the case list's DECLARED OMISSIONS, the lines `<case> not_applicable
    <language> - <why>`: a language that has no form of a case (MATLAB has no DLPack owner) prints the line
    `XLANG<TAB><case><TAB><part><TAB>NOT_APPLICABLE<TAB><why>` for each part, which the verdict lists and never counts as
    agreement (tools/ops/cross_language_verdict.py `rule_not_applicable`). A language that is none of LANGUAGES is
    refused."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            parts = line.rstrip("\n").split("\t")
            if line.startswith("#") or len(parts) != 5 or parts[1] != "not_applicable":
                continue
            if parts[2] not in LANGUAGES:
                raise ValueError("%s:%d: %r is none of the ten languages" % (path, n, parts[2]))
            out[(parts[2], parts[0])] = parts[4]
    return out


def omitted(lang, case):
    """(lane w691) The why of `lang`'s declared omission of `case` (`not_applicable`), or None: its runner prints the
    NOT_APPLICABLE line for each of the case's parts in place of the call."""
    return not_applicable().get((lang, case))


#: (lane w691) THE CPU DLPACK ELEMENT (a case of kind `dlpack`): a function case restated with each array LENT as a
#: kDLCPU DLPack tensor by the core (each language's lend: C mojolearn_dlpack_lend, C++ mojolearn::dlpack_lend, Go
#: LendDLPack, Rust DlpackTensor::lend, Julia dlpack_lend, R dlpack_lend, Lean DLPackTensor.lend, Mojo dlpack_lend) and
#: given to the same call in the direct form (MOJOLEARN_LAYOUT_DLPACK), the tensor freed once after it. Its answer line is
#: the host array's: the verdict checks its digests equal its target case's (`same_as`). Only these dtypes are lent.
DLPACK_DTYPES = ("F32", "F64", "I32", "I64")


def _dlpack_case(name, target, done):
    """(case, None) of a `dlpack` line restating the function case `target` (already normalized in `done`), or (None,
    why)."""
    base = next((c for c in done if c["case"] == target), None)
    if base is None:
        return None, "its target %s is no function case listed before it" % target
    if base["kind"] != "function" or not base["arrays"]:
        return None, "its target %s is not a function case with arrays" % target
    if any(dtype not in DLPACK_DTYPES for _k, dtype, *_rest in base["arrays"]):
        return None, "an array of %s is of a dtype the core does not lend (%s)" % (target, " / ".join(DLPACK_DTYPES))
    case = dict(base)
    case.update({"case": name, "dlpack": True, "same_as": target})
    return case, None


def cases(plans):
    """Every listed case, normalized (module note); a case that cannot be made plain goes to GAPS instead."""
    entries, _families = read_list()
    out = []
    for name, kind, target, method, _why in entries:
        if kind == "state":
            continue  # (audit w632a: the state cases are `state_cases`')
        if kind == "dlpack":
            case, why = _dlpack_case(name, target, out)  # (lane w691: a function case's arrays lent as tensors)
        elif kind == "estimator":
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
           "I32": ("int32_t", "MOJOLEARN_DTYPE_I32"), "I64": ("int64_t", "MOJOLEARN_DTYPE_I64"),
           # (lane w669) a state element's list of str: the TEXT array, each value's UTF-8 and one NUL
           "TEXT": ("char", "MOJOLEARN_DTYPE_TEXT")}


def text_packed(values):
    """(lane w669) A list of str as the core's TEXT array: each value's UTF-8 followed by one NUL, back to back (the
    C runner's literal; the form every adapter packs a list of str in)."""
    return "".join(v + "\0" for v in values)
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


C_HEAD = r'''/* (audit w632a: mkdtemp, POSIX.1-2008, for the state cases' own temporary directory under -std=c11; lane w843: macOS
 * declares it in unistd.h, and only with its own names on) */
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
        case MOJOLEARN_DTYPE_TEXT: return "TEXT";  /* (lane w669) a list of str, digested as the list it is */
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

/* output `output` of RESULT `result` digested in the answer's form (rank 2 at most); 0, or -1 (printed: refused) */
static int digest_field(const char *name, const char *part, int64_t result, const char *output) {
    int64_t rank = 0, shape[8] = {0}, rows = 0, cols = 0, dtype = -1;
    if (mojolearn_result_shape(result, output, &rank, shape) != 0
        || mojolearn_result_get(result, output, NULL, 0, -1, &rows, &cols, &dtype) != 0) {
        refused(name, part);
        return -1;
    }
    if (rank > 2) {
        printf("XLANG\t%s\t%s\tREFUSED\tthe output is of rank %lld (the test digests rank 2 at most)\n", name, part,
               (long long)rank);
        return -1;
    }
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        /* (lane w669) a list of str: its `rows` values NUL-ended in `cols` bytes (mojolearn_result_get's TEXT words),
         * handed to digest as that TEXT array of rank 1, [rows] (the core's text digest; audit lane w669a: was rank 2
         * [rows, 1], which THE LAYOUT reads as [values, bytes] when rows is 1, one byte); printed rows x 1 */
        const int64_t text_form[2] = {rows, 1};
        char *bytes = (char *)calloc((size_t)(cols > 0 ? cols : 1), 1);
        int text_rc = 0;
        if (bytes == NULL || mojolearn_result_get(result, output, bytes, cols, -1, &rows, &cols, &dtype) != 0) {
            refused(name, part);
            text_rc = -1;
        } else {
            print_digest(name, part, bytes, 1, text_form, MOJOLEARN_DTYPE_TEXT);
        }
        free(bytes);
        return text_rc;
    }
    int64_t count = 1;
    for (int64_t k = 0; k < rank; ++k) count *= shape[k];
    const int64_t form[2] = {rank == 0 ? 1 : shape[0], rank == 2 ? shape[1] : 1};
    size_t item = item_of(dtype);
    void *data = calloc((size_t)(count > 0 ? count : 1), item ? item : 1);
    int rc = 0;
    if (data == NULL || mojolearn_result_get(result, output, data, count * (int64_t)item, -1, &rows, &cols, &dtype) != 0) {
        refused(name, part);
        rc = -1;
    } else {
        print_digest(name, part, data, 2, form, dtype);
    }
    free(data);
    return rc;
}

/* (audit w632a) method `method` of `estimator` on state (family, state) as an ADMIT call (mojolearn_member_call_named):
 * `n` text values, `n_arrays` block arrays; its RESULT into *result. 0, or the core's refusal */
static int64_t admit_call(const char *estimator, const char *method, int64_t family, int64_t state, int64_t n,
                          const char *const *keys, const char *const *texts, int64_t n_arrays,
                          const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
                          const int64_t *const *shapes, const int64_t *dtypes, int64_t *result) {
    int64_t op = 0, query = -1, said = -1;
    int64_t kinds[4] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double numbers[4] = {0.0, 0.0, 0.0, 0.0}, value = 0.0;
    int64_t integers[4] = {0, 0, 0, 0};
    if (mojolearn_estimator_method(estimator, method, 0, NULL, 0, NULL, &op, NULL, NULL, NULL, &said, NULL, &query) != 0)
        return 1;
    return mojolearn_member_call_named(family, state, op, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0, 0, n,
                                       n ? keys : NULL, kinds, numbers, integers, n ? texts : NULL, NULL, NULL,
                                       n_arrays, array_keys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL,
                                       query >= 0 ? query + 1 : 0, &value, result);
}

/* (audit w632a) public function `path` with `n` values (text, or one ESTIMATOR: its handle in integers); RESULT into
 * *result. 0, or the core's refusal */
static int64_t call_function(const char *path, int64_t n, const char *const *keys, const int64_t *kinds,
                             const int64_t *integers, const char *const *texts, int64_t n_arrays,
                             const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
                             const int64_t *const *shapes, const int64_t *dtypes, int64_t *result) {
    int64_t function = -1, n_params = 0, n_in = 0, n_outputs = 0;
    double numbers[4] = {0.0, 0.0, 0.0, 0.0}, values[16];
    if (mojolearn_function_find(path, &function) != 0
        || mojolearn_function_describe(function, &n_params, &n_in, &n_outputs, NULL, NULL, NULL) != 0)
        return 1;
    return mojolearn_function_call(function, n, keys, kinds, numbers, integers, texts, NULL, NULL, n_arrays, array_keys,
                                   arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, values,
                                   n_outputs < 16 ? n_outputs : 16, result);
}

/* (audit w632a) the ONE new state a function's RESULT answers in field `field` ([family, handle] int64 words): 0, or
 * -1 when it holds none */
static int one_state(int64_t result, const char *field, int64_t *family, int64_t *state) {
    int64_t words[2] = {0, 0}, rows = 0, cols = 0, dtype = -1;
    if (mojolearn_result_get(result, field, words, (int64_t)sizeof words, -1, &rows, &cols, &dtype) != 0
        || dtype != MOJOLEARN_DTYPE_I64 || words[1] == 0)
        return -1;
    *family = words[0];
    *state = words[1];
    return 0;
}

/* (audit w632a) A STATE FROM A FUNCTION, THEN A METHOD ON IT: a SingleCellData made and set its `n` elements (lane
 * w651: slot, key, one dense array of dtype x rows x cols each; was X alone), one workflow step `step` run on it by
 * the core (lane w657a: adapters.single_cell.run with `step_arguments`), written by write_h5ad into this
 * program's own temporary directory `dir`, read back by read_h5ad (its one new state), get(slot, key) of each element
 * of the container read back digested (its part). A refusal before the read is printed for every part. Every state
 * freed once, also on a refusal */
static void refused_all(const char *name, int64_t n, const char *const *parts) {
    char text[4096];
    refusal_text(text, (int64_t)sizeof text);
    for (int64_t k = 0; k < n; ++k)  /* small-loop(the case's few elements) */
        printf("XLANG\t%s\t%s\tREFUSED\t%s\n", name, parts[k], text[0] ? text : "(no text)");
}

static void state_h5ad_case(const char *name, const char *dir, const char *file, int64_t n, const char *const *slots,
                            const char *const *keys, const char *const *parts, const void *const *datas,
                            const int64_t *dtypes, const int64_t *rows, const int64_t *cols, const char *step,
                            const char *step_arguments) {
    ++cases_run;
    char path[4096];
    /* (audit w651a: the file's name is the case's, STATE_FILE, as every other runner reads it; was typed here) */
    snprintf(path, sizeof path, "%s/%s", dir, file);
    int64_t family = 0, state = 0, result = 0, back_family = 0, back = 0;
    if (mojolearn_estimator_new_named("SingleCellData", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state) != 0) {
        refused_all(name, n, parts);
        return;
    }
    static const char *const set_keys[] = {"slot", "key"};
    static const char *const data_key[] = {"data"};
    const int64_t data_rank[] = {2};
    for (int64_t k = 0; k < n; ++k) {  /* small-loop(the case's few elements) */
        const char *const set_texts[] = {slots[k], keys[k]};
        const void *const data_ptr[] = {datas[k]};
        const int64_t data_extents[] = {rows[k], cols[k]};
        const int64_t *const data_shape[] = {data_extents};
        const int64_t data_dtype[] = {dtypes[k]};
        if (admit_call("SingleCellData", "set", family, state, 2, set_keys, set_texts, 1, data_key, data_ptr,
                       data_rank, data_shape, data_dtype, &result) != 0) {
            refused_all(name, n, parts);
            mojolearn_member_free(family, state);
            return;
        }
        if (result != 0) mojolearn_result_free(result);
        result = 0;
    }
    /* (lane w657a) ONE WORKFLOW STEP run by the core on the container (adapters.single_cell.run: its outputs written
     * into it), between the sets and the write */
    static const char *const step_keys[] = {"function", "arguments", "container"};
    const int64_t step_kinds[] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_ESTIMATOR};
    const int64_t step_integers[] = {0, 0, state};
    const char *const step_texts[] = {step, step_arguments, NULL};
    if (call_function("adapters.single_cell.run", 3, step_keys, step_kinds, step_integers, step_texts, 0, NULL, NULL,
                      NULL, NULL, NULL, &result) != 0) {
        refused_all(name, n, parts);
        mojolearn_member_free(family, state);
        return;
    }
    if (result != 0) mojolearn_result_free(result);
    result = 0;
    static const char *const write_keys[] = {"filepath", "adata"};
    const int64_t write_kinds[] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_ESTIMATOR};
    const int64_t write_integers[] = {0, state};
    const char *const write_texts[] = {path, NULL};
    if (call_function("adapters.h5ad.write_h5ad", 2, write_keys, write_kinds, write_integers, write_texts, 0, NULL,
                      NULL, NULL, NULL, NULL, &result) != 0) {
        refused_all(name, n, parts);
        mojolearn_member_free(family, state);
        return;
    }
    if (result != 0) mojolearn_result_free(result);
    result = 0;
    mojolearn_member_free(family, state);
    static const char *const read_keys[] = {"path"};
    const int64_t read_kinds[] = {MOJOLEARN_VALUE_TEXT};
    const int64_t read_integers[] = {0};
    const char *const read_texts[] = {path};
    if (call_function("adapters.h5ad.read_h5ad", 1, read_keys, read_kinds, read_integers, read_texts, 0, NULL, NULL,
                      NULL, NULL, NULL, &result) != 0) {
        refused_all(name, n, parts);
        remove(path);
        return;
    }
    remove(path);  /* (the file is read: the runner's own temporary file goes) */
    int taken = one_state(result, "adata", &back_family, &back);
    mojolearn_result_free(result);
    result = 0;
    if (taken != 0) {
        for (int64_t k = 0; k < n; ++k)  /* small-loop(the case's few elements) */
            printf("XLANG\t%s\t%s\tREFUSED\tread_h5ad answered no new state\n", name, parts[k]);
        return;
    }
    for (int64_t k = 0; k < n; ++k) {  /* small-loop(the case's few elements) */
        const char *const get_texts[] = {slots[k], keys[k]};
        if (admit_call("SingleCellData", "get", back_family, back, 2, set_keys, get_texts, 0, NULL, NULL, NULL, NULL,
                       NULL, &result) != 0)
            refused(name, parts[k]);
        else
            (void)digest_field(name, parts[k], result, "data");
        if (result != 0) mojolearn_result_free(result);
        result = 0;
    }
    mojolearn_member_free(back_family, back);
}

/* (audit w632a) THE PACKAGED MODEL IMPORTED BY ITS FILE NAME (import_model, the catalog's import line: found in the
 * package's models directory), its one new state run once on its `n` inputs in input order (lane w705b: a list, each of
 * any rank and dtype; was one float32 array of rank 4) and output `output`, item `index` of the run's list, digested.
 * An input whose `given` is NULL is a float32 array of `fill` everywhere (every language's layout holds the same
 * bytes) */
enum { IMPORT_INPUTS_MAX = 4 };
static void state_import_case(const char *name, const char *source, int64_t n, const void *const *given,
                              const int64_t *ranks, const int64_t *const *shapes, const int64_t *dtypes, float fill,
                              const char *list, int64_t index, const char *output) {
    ++cases_run;
    int64_t result = 0, family = 0, state = 0;
    static const char *const keys[] = {"source"};
    const int64_t kinds[] = {MOJOLEARN_VALUE_TEXT};
    const int64_t integers[] = {0};
    const char *const texts[] = {source};
    if (call_function("import_model", 1, keys, kinds, integers, texts, 0, NULL, NULL, NULL, NULL, NULL, &result) != 0) {
        refused(name, output);
        return;
    }
    int taken = one_state(result, "program", &family, &state);
    mojolearn_result_free(result);
    result = 0;
    if (taken != 0) {
        printf("XLANG\t%s\t%s\tREFUSED\timport_model answered no new state\n", name, output);
        return;
    }
    static const char *const array_keys[IMPORT_INPUTS_MAX] = {"arrays", "arrays", "arrays", "arrays"};
    const void *ptrs[IMPORT_INPUTS_MAX] = {NULL, NULL, NULL, NULL};
    float *filled[IMPORT_INPUTS_MAX] = {NULL, NULL, NULL, NULL};
    int ready = n <= IMPORT_INPUTS_MAX;
    for (int64_t j = 0; ready && j < n; ++j) {  /* small-loop(the model's inputs: at most IMPORT_INPUTS_MAX) */
        ptrs[j] = given[j];
        if (given[j] != NULL) continue;
        int64_t count = 1;
        for (int64_t k = 0; k < ranks[j]; ++k) count *= shapes[j][k];
        filled[j] = (float *)calloc((size_t)(count > 0 ? count : 1), sizeof(float));
        if (filled[j] == NULL) {
            ready = 0;
            break;
        }
        for (int64_t k = 0; k < count; ++k) filled[j][k] = fill;  /* (the input's elements, once) */
        ptrs[j] = filled[j];
    }
    /* (lane w651) the run's answer is the per-output LIST `list` of fields "<list>.<k>" with its "@nesting" fields
     * (core/member_result.mojo member_result_per_output_list): the digested output is the field "<list>.<index>" */
    char field[256] = {0};
    snprintf(field, sizeof field, "%s.%lld", list, (long long)index);
    if (!ready)
        printf("XLANG\t%s\t%s\tREFUSED\tno memory for the model's inputs\n", name, output);
    else if (admit_call("ImportedProgram", "run", family, state, 0, NULL, NULL, n, array_keys, ptrs, ranks, shapes,
                        dtypes, &result) != 0)
        refused(name, output);
    else
        (void)digest_field(name, output, result, field);
    if (result != 0) mojolearn_result_free(result);
    for (int64_t j = 0; j < IMPORT_INPUTS_MAX; ++j) free(filled[j]);
    mojolearn_member_free(family, state);
}

/* a function case: called with its values and arrays, its one output read from the RESULT and digested */
/* lane w691 (ABI 17; the CPU DLPack element): a host array of `rank` extents `shape` (C order, `item` bytes per
 * element) LENT as a kDLCPU DLPack tensor by the core (mojolearn_dlpack_lend: no copy, the tensor's layout written by the
 * core), its address in *managed (0 when refused: the call then refuses the NULL tensor in its words); the caller frees
 * it once with mojolearn_dlpack_free after the call that reads it. The descriptor's words by position (data, dtype,
 * rank, unit, flags, count, eight extents, eight byte strides). */
static void lend_c(const void *data, int64_t dtype, int64_t item, int64_t rank, const int64_t *shape,
                   int64_t *managed) {
    mojolearn_strided d;
    memset(&d, 0, sizeof d);
    d.data = data;
    d.dtype = dtype;
    d.rank = rank;
    d.unit = -1;
    int64_t *w = (int64_t *)&d;
    int64_t step = item;
    for (int64_t a = rank - 1; a >= 0; --a) {
        w[6 + a] = shape[a];
        w[14 + a] = step;
        step *= shape[a] > 0 ? shape[a] : 1;
    }
    *managed = 0;
    if (mojolearn_dlpack_lend(&d, 0, NULL, NULL, managed) != 0) *managed = 0;
}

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
    attribute, fields = case.get("attribute"), case.get("attribute_rows") or []
    if attribute:
        out.append("    static const char *const f%d[] = {%s};" % (k, ", ".join(c_str(f) for f, _part, _dtype in fields)))
        out.append("    static const char *const p%d[] = {%s};" % (k, ", ".join(c_str(part) for _f, part, _dtype in fields)))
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
    lent = case.get("dlpack") and n
    if lent:
        # lane w691 (the CPU DLPack element): each array lent as a kDLCPU tensor by the core (`lend_c`), given in the
        # direct form (its address, MOJOLEARN_LAYOUT_DLPACK, rank 0, no shape), freed once after the call
        out.append("    int64_t m%d[%d] = {0};" % (k, n))
        for j, (key, dtype, shape, data, _pos) in enumerate(case["arrays"]):
            out.append("    lend_c(a%d_%d, %s, %d, %d, s%d_%d, &m%d[%d]);" % (
                k, j, C_DTYPE[dtype][1], 8 if dtype in ("F64", "I64") else 4, len(shape), k, j, k, j))
        ptrs = ["(const void *)(intptr_t)m%d[%d]" % (k, j) for j in range(n)]
        ranks = ["0"] * n
        shapes = ["NULL"] * n
        dtypes = ["MOJOLEARN_LAYOUT_DLPACK"] * n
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
    if lent:
        out += ["    for (int j = 0; j < %d; ++j) mojolearn_dlpack_free((void *)(intptr_t)m%d[j], 0);" % (n, k)]
    return ["    {"] + ["    " + line for line in out] + ["    }"]


def render_c(normalized, states=None):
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
    out += _c_states(states or [])
    out += ["    printf(\"XLANG_END\\t%lld\\n\", (long long)cases_run);", "    return 0;", "}", ""]
    return "\n".join(out)


def _c_states(states):
    """(audit w632a) The state cases (`state_cases`) in C: one temporary directory of this program's own (mkdtemp, in
    its working directory), then each case's calls (state_h5ad_case, state_import_case)."""
    if not states:
        return []
    out = ["    {", "        /* the state cases' own temporary directory (the h5ad round trip writes its file there) */",
           "        char dir[] = \"xlang_state_XXXXXX\";", "        const char *made = mkdtemp(dir);"]
    for k, case in enumerate(states):
        if case["form"] == "h5ad":
            # (lane w651) every element: its slot, key, part, values, dtype word and rows x cols, in set order
            elements = case["elements"]
            for j, (_slot, _key, dtype, _rows, _cols, data, _part) in enumerate(elements):
                ctype, _word = C_DTYPE[dtype]
                if dtype == "TEXT":
                    # (lane w669) the text element: its values NUL-ended in one literal (the TEXT array)
                    out.append("        static const char sv%d_%d[] = %s;" % (k, j, c_str(text_packed(data))))
                    continue
                out.append("        static const %s sv%d_%d[] = %s;" % (ctype, k, j, _c_data(ctype, data, dtype)))
            out += ["        static const char *const ss%d[] = {%s};" % (k, ", ".join(c_str(e[0]) for e in elements)),
                    "        static const char *const sk%d[] = {%s};" % (k, ", ".join(c_str(e[1]) for e in elements)),
                    "        static const char *const sp%d[] = {%s};" % (k, ", ".join(c_str(e[6]) for e in elements)),
                    "        const void *const sd%d[] = {%s};" % (k, ", ".join("sv%d_%d" % (k, j)
                                                                         for j in range(len(elements)))),
                    "        static const int64_t st%d[] = {%s};" % (k, ", ".join(C_DTYPE[e[2]][1] for e in elements)),
                    "        static const int64_t sr%d[] = {%s};" % (k, ", ".join(str(e[3]) for e in elements)),
                    "        static const int64_t sc%d[] = {%s};" % (k, ", ".join(str(e[4]) for e in elements)),
                    "        if (made == NULL) {", "            ++cases_run;"]
            out += ["            printf(\"XLANG\\t%%s\\t%%s\\tREFUSED\\tno temporary directory\\n\", %s, %s);" % (
                c_str(case["case"]), c_str(e[6])) for e in elements]
            out += ["        } else {",
                    "            state_h5ad_case(%s, made, %s, %d, ss%d, sk%d, sp%d, sd%d, st%d, sr%d, sc%d, %s, %s);" % (
                        c_str(case["case"]), c_str(case["file"]), len(elements), k, k, k, k, k, k, k,
                        c_str(case["step"]["function"]), c_str(case["step"]["arguments"])),
                    "        }"]
        else:
            # (lane w705b) the model's inputs in order: each its extents, dtype word and literal data (NULL: a float32
            # array of the case's fill)
            given = []
            for j, (_key, dtype, shape, data) in enumerate(case["inputs"]):
                out.append("        static const int64_t se%d_%d[] = {%s};" % (
                    k, j, ", ".join("INT64_C(%d)" % s for s in shape)))
                if data is None:
                    given.append("NULL")
                    continue
                ctype, _word = C_DTYPE[dtype]
                out.append("        static const %s si%d_%d[] = %s;" % (ctype, k, j, _c_data(ctype, data, dtype)))
                given.append("si%d_%d" % (k, j))
            n = len(case["inputs"])
            out += ["        const void *const sg%d[] = {%s};" % (k, ", ".join(given)),
                    "        static const int64_t sr%d[] = {%s};" % (k, ", ".join(str(len(i[2])) for i in case["inputs"])),
                    "        const int64_t *const sh%d[] = {%s};" % (k, ", ".join("se%d_%d" % (k, j) for j in range(n))),
                    "        static const int64_t st%d[] = {%s};" % (k, ", ".join(
                        C_DTYPE[i[1]][1] for i in case["inputs"])),
                    "        state_import_case(%s, %s, %d, sg%d, sr%d, sh%d, st%d, (float)%s, %s, %d, %s);" % (
                        c_str(case["case"]), c_str(case["source"]), n, k, k, k, k, c_number(case["fill"]),
                        c_str(case["list"]), case["index"], c_str(case["output"]))]
    # (lane w651) the runner's temporary directory goes when the cases are done (the h5ad case removed its file)
    return out + ["        if (made != NULL) remove(made);", "    }"]


def render(manifest, conformance, function_conformance=None):
    """The C runner (the other nine are their templates'). The manifest is read once (plan.build_plans)."""
    plan.manifest_facts_check(manifest)
    plans = plan.build_plans(manifest, conformance, function_conformance)
    return {RUNNERS["c"]: render_c(cases(plans), state_cases(plans))}
