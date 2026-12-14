# SPDX-License-Identifier: Apache-2.0
"""Replay of the language-neutral conformance cases (the ONE shared case file src/capi/tests/conformance.cases, written
by tools/ops/gen_function_schema.py from the schema's member and function conformance and the member case files
member_cases_*.json; read here by a small parser, `_load_cases`; a record kind it does not know is an error) for
every served estimator and function: construction with the defaults, the generic refusal at its stage, the unknown fit
keyword, labels (numeric and text) through the core, a target axis, the fitted digest, the device and numeric_mode
rules; and every MEMBER CASE (M records) through the one fixed interpreter at the end of this file.

One test per case: independent, no shared state (pytest -n <cores>)."""
import inspect
import json
import math
import os
import struct
import types
import warnings
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")  # the replay builds its fixtures with numpy (the no-numpy path: test_runtime.py)

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _generated_estimators as gen  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

COLUMN = ml.column()
#: the repository root (this file is two levels below it)
REPO = Path(__file__).resolve().parents[2]


# ---- THE ONE CASE FILE (thin-core audit, 2026-12-09: Layer 3 of adapters-dedup-PLAN.md for Python; was the generated
# tests/conformance_generated.py, whose emitter python_template.py `conformance_py` is deleted). Format: tools/ops/
# conformance_cases.py. The Python rules that emitter applied are below as data or as the same rule over the record.

#: python_template.py WHOLE_SKIPS: the skip kinds with no Python case (c_pending / unrouted: refused by name)
_WHOLE_SKIPS = ("c_pending", "unrouted", "spec", "nested", "own_smoke")
#: python_template.py FIT_FORM_WORDS / RUNNER_FIT_FORMS: the fit forms `fit_case` replays
_FIT_FORM_WORDS = {0: "xy", 1: "y_only", 2: "label_counts", 3: "y_column", 4: "y_pairs"}
_RUNNER_FIT_FORMS = ("xy", "y_only", "label_counts", "y_column", "y_pairs")
#: python_template.py `runner_reason` (its rules that read the Python class's plan, not the case): the served cases this
#: runner cannot replay, with the template rule's words
#: (lane last-py, adapters-last item 3: VAR, ExponentialSmoothing, AutoARIMA, GEE, MixedLM, MixedGLM and
#: UnobservedComponents, "its fit takes neither X nor y", REPLAY now: a fit of no data inputs is called with none, its
#: arrays the constructor's, as capi_smoke.c `case_fit_call` passes none (`fit_case`); AutoARIMA's search runs first by
#: its case's `before_fit_method`)
_UNREPLAYED_RULES = {
    "STL": "its fit answers a DecomposeResult, the runner reads the fitted estimator",
    "WaveletPacket": "its constructor takes the data and fits (construct_input), the runner calls fit",
}
#: (lane fix-py-conf: `_X_COLUMNS`, {"NonlinearMixedEffects": 2}, deleted: a fit taking X column by column is read
#: from the manifest's "input_names" by `python_inputs`, for every class and method)
_TRUE_WORDS, _FALSE_WORDS = {"true", "1", "yes"}, {"false", "0", "no"}
_NUMBER_WORDS = {"inf": math.inf, "+inf": math.inf, "-inf": -math.inf, "nan": math.nan}
#: the record kinds this runner reads (tools/ops/conformance_cases.py KINDS); any other kind is an error
_RECORD_KINDS = ("F", "E", "S", "V", "X", "M")


def _unescape(text):
    """A token's text (tools/ops/conformance_cases.py `_text`): \\\\, \\t, \\n, \\r and \\xNN."""
    if "\\" not in text:
        return text
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt == "x":
                out.append(chr(int(text[i + 2:i + 4], 16)))
                i += 4
                continue
            out.append({"\\": "\\", "t": "\t", "n": "\n", "r": "\r"}.get(nxt, nxt))
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _value(tokens, at):
    """(the JSON value whose pre-order tokens start at `at`, the index after them)."""
    tok = tokens[at]
    head, rest = tok[:1], tok[1:]
    if head == "n":
        return None, at + 1
    if head == "t":
        return True, at + 1
    if head == "f":
        return False, at + 1
    if head == "i":
        return int(rest), at + 1
    if head == "d":
        return float(rest), at + 1
    if head == "s":
        return _unescape(rest), at + 1
    if head == "a":
        items, at = [], at + 1
        for _ in range(int(rest)):  # driver-loop: over one array's values
            v, at = _value(tokens, at)
            items.append(v)
        return items, at
    if head == "o":
        obj, at = {}, at + 1
        for _ in range(int(rest)):  # driver-loop: over one object's entries
            key = _unescape(tokens[at][1:])
            obj[key], at = _value(tokens, at + 1)
        return obj, at
    raise ValueError("conformance.cases: an unknown token %r" % tok)


def _read_cases():
    """{kind: [record values]} and the header (schema hash, counts) of the case file (MOJOLEARN_CASES when set, the
    sabotage copy; else src/capi/tests/conformance.cases)."""
    path = Path(os.environ.get("MOJOLEARN_CASES") or REPO / "src" / "capi" / "tests" / "conformance.cases")
    records, counts, schema_hash = {k: [] for k in _RECORD_KINDS}, {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:  # driver-loop: over the file's records
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#"):
                words = line[1:].split()
                if words[:1] == ["count"] and len(words) == 3:
                    counts[words[1]] = int(words[2])
                elif words[:1] == ["schema_hash"]:
                    schema_hash = int(words[1])
                continue
            tokens = line.split("\t")
            if tokens[0] not in records:
                # lane mrun-py (2026-12-09): a record kind this runner does not know is an error naming it, so a future
                # kind can never be skipped silently (it was `records.setdefault`: read and never replayed)
                raise ValueError("conformance.cases: a record of kind %r, which this runner does not know (it reads %s)"
                                 % (tokens[0], ", ".join(_RECORD_KINDS)))
            value, _end = _value(tokens, 1)
            records[tokens[0]].append(value)
    for kind in counts:
        if kind not in records:
            raise ValueError("conformance.cases: the header counts records of kind %r, which this runner does not "
                             "know (it reads %s)" % (kind, ", ".join(_RECORD_KINDS)))
    return records, counts, schema_hash


def _stated(kind, value):
    """plan.py `stated_value`: a case value as the Python value of its kind, or raise ValueError (the case is left)."""
    if kind in ("None", "none"):
        return None
    if kind == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and math.isfinite(value) and value == int(value):
            return int(value)
        if isinstance(value, str):
            return int(value.strip(), 10)
    elif kind == "float":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):
            word = value.strip().lower()
            return _NUMBER_WORDS[word] if word in _NUMBER_WORDS else float(word)
    elif kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in _TRUE_WORDS | _FALSE_WORDS:
            return value.strip().lower() in _TRUE_WORDS
    elif kind == "str" and isinstance(value, str):
        return value
    elif kind == "numbers" and isinstance(value, list):
        return tuple(float(x) for x in value)  # (python_template.py `case_value`: a tuple of floats)
    elif kind == "array" and isinstance(value, list):
        return value
    elif kind == "texts" and isinstance(value, list) and all(isinstance(x, str) for x in value):
        return list(value)
    elif kind == "integers" and isinstance(value, list):
        return np.asarray(value, dtype=np.int64)  # (an int64 array, so the runtime sends INTEGERS exactly)
    raise ValueError("the stated value %r is no %s" % (value, kind))


def _fixture(fx):
    """python_template.py `fixture_line`: x and y as floats, y_codes as ints, every other key as it is."""
    out = dict(fx)
    out["rows"], out["cols"] = int(fx.get("rows", 0)), int(fx.get("cols", 0))
    for key, conv in (("x", float), ("y", float), ("y_codes", int)):
        try:
            out[key] = [conv(v) for v in fx.get(key, [])]
        except (TypeError, ValueError):
            out[key] = list(fx.get(key, []))
    return out


def _served(name):
    return isinstance(getattr(gen, name, None), type) and issubclass(getattr(gen, name), rt._Estimator)


def _case(e):
    """python_template.py `case_lines`: one member case as the dict the tests below read."""
    r = e.get("refusal")
    value = None
    if r:
        try:
            value = _stated(r["kind"], r.get("value"))
        except ValueError:
            r = None  # (a refusal value Python cannot pass: the case replays without it)
    dev, md = e.get("device"), e.get("mode")
    form = e.get("fit_form", "xy")
    return {"estimator": e["name"], "fixture": e.get("fixture", "shared"),
            "param": r["param"] if r else None, "value": value, "stage": r.get("stage") if r else None,
            "text": r["text"] if r else None,
            "construct": [(c["param"], _stated(c["kind"], c.get("value"))) for c in e.get("construct", [])],
            "fit_keywords": [(c["param"], _stated(c["kind"], c.get("value"))) for c in e.get("fit_keywords", [])],
            "before_fit": e.get("before_fit"), "before_fit_method": e.get("before_fit_method"),
            "unknown_keyword": e.get("unknown_keyword"),
            "labels": bool(e.get("labels")), "targets": int(e.get("targets", 0)), "digest": bool(e.get("digest")),
            "device": ({"param": dev["param"], "stage": dev["stage"], "on_cpu": dev["on_cpu"]["text"],
                        "on_gpu": dev["on_gpu"]["text"]} if dev else None),
            "mode": {"param": md["param"], "stage": md["stage"], "on_fast": md["on_fast"]["text"]} if md else None,
            "fit_form": _FIT_FORM_WORDS.get(form, str(form)) if isinstance(form, int) else str(form),
            "gpu_only": bool(e.get("gpu_only"))}


def _load_cases():
    """The case file as the tests' data (python_template.py `conformance_py`'s split, applied to the records)."""
    records, counts, schema_hash = _read_cases()
    fixtures = records["F"][0] if records["F"] else {}
    fixtures = {k: _fixture(fx) for k, fx in fixtures.items()}
    skipped, unreplayed, cases = [], [], []
    for e in records["E"]:  # driver-loop: over the estimator records
        name = e["name"]
        if e.get("skip") in _WHOLE_SKIPS:
            skipped.append((name, e["skip"]))
            continue
        if not _served(name):
            skipped.append((name, "not offered in Python (see _generated_estimators.py)"))
            continue
        try:
            case = _case(e)
        except ValueError as why:
            skipped.append((name, "LEFT: a construct or fit value Python cannot pass: %s" % why))
            continue
        if case["fixture"] not in fixtures:
            skipped.append((name, "LEFT: its fixture %s is not in conformance.cases" % case["fixture"]))
            continue
        why = None
        if case["fit_form"] not in _RUNNER_FIT_FORMS:
            why = "its fit form %s (the runner replays %s)" % (case["fit_form"], ", ".join(_RUNNER_FIT_FORMS))
        else:
            why = _UNREPLAYED_RULES.get(name)
        if not why and case["before_fit"]:
            # the case's first stage, called by its name (`before_fit_method`, lane core11 / thin9-g3: AutoARIMA.search);
            # a class that does not offer it is left with that reason (was the search for an X-less partial fit slot)
            if not case["before_fit_method"] or not callable(getattr(getattr(gen, name), case["before_fit_method"],
                                                                     None)):
                why = "its first stage %s before the fit, which the Python class does not offer" % (
                    case["before_fit_method"],)
        if why:
            unreplayed.append((name, "LEFT: %s" % why))
            continue
        cases.append(case)
    splits = []
    for c in records["S"]:  # driver-loop: over the split records
        nested = c.get("nested")
        if not _served(c["estimator"]) or (nested is not None and not _served(nested["estimator"])):
            continue
        splits.append({"estimator": c["estimator"], "method": c["method"], "rows": c["rows"], "cols": c["cols"],
                       "outputs": c["outputs"], "counts": list(c["counts"]),
                       "nested": (nested["param"], nested["estimator"]) if nested is not None else None,
                       "whole": bool(c.get("whole", True)), "x": list(c["x"]), "y": list(c["y"])})
    return types.SimpleNamespace(CONFORMANCE_SCHEMA_HASH=schema_hash, FIXTURES=fixtures, SKIPPED=skipped,
                                 UNREPLAYED=unreplayed, CASES=cases, SPLIT_CASES=splits, FUNCTION_CASES=records["X"],
                                 MEMBER_CASES=records["M"], RECORDS={k: len(v) for k, v in records.items()},
                                 COUNTS=counts)


C = _load_cases()


def test_the_case_file_is_read_whole():
    """Every record kind the header counts is read, as many as it says (a record cut short fails here)."""
    for kind, n in sorted(C.COUNTS.items()):
        print("cases %s %d" % (kind, C.RECORDS.get(kind, 0)))
        assert C.RECORDS.get(kind, 0) == n, "the case file's header counts %d %s records, %d read" % (
            n, kind, C.RECORDS.get(kind, 0))
    print("skipped %d" % (len(C.SKIPPED) + len(C.UNREPLAYED)))


# ---- helpers


def fixture_x(name):
    fx = C.FIXTURES[name]
    return np.asarray(fx["x"], dtype=np.float64).reshape(fx["rows"], fx["cols"])


def estimator_class(name):
    return getattr(gen, name)


# ---- the manifest's Python forms (lane fix-py-conf, 2026-12-10). A case names a method's inputs by the C interface's
# words (X, y, sample_weight: the x / y / weights descriptors); the generated Python method names them as the manifest's
# "input_names" say (Cholesky.fit(A), the meta-learners' Y, the survival fitters' durations, NonlinearMixedEffects's X
# as ID, TIME), takes some at construction ("construct_input": WaveletPacket(data), BatchFeed(batches)), takes a ragged
# y as its items ("python_ragged": MultiLabelBinarizer.fit(y) of label sets, the C's counts X and values y), and
# offers some methods under Python's own name ("python_name": call -> __call__). The runner reads those rules from the
# manifest the generated code is made from (src/capi/mojolearn_api.json, read once), never per case.

_API_PATH = REPO / "src" / "capi" / "mojolearn_api.json"
_API = {}
#: the C input a case array's `to` names (conformance_cases.py: "x" / "y" / "weights" descriptors)
_TO_INPUT = {"x": "X", "y": "y", "weights": "sample_weight"}


def _api():
    """({estimator: its manifest entry}, {(estimator, method): its method entry}, {function path: its entry}), read
    once per process."""
    if not _API:
        with open(_API_PATH, encoding="utf-8") as f:
            api = json.load(f)
        estimators, methods = {}, {}
        for e in api.get("estimators", ()):  # driver-loop: over the manifest's estimators (once)
            estimators[e["name"]] = e
            for m in list(e.get("methods", ())) + list(e.get("offered_methods", ())):
                methods.setdefault((e["name"], m["name"]), m)
        _API.update(estimators=estimators, methods=methods,
                    functions={f["path"]: f for f in api.get("functions", ())})
    return _API


def api_method(cls_name, method):
    """The manifest entry of `cls_name.method` (by the core's method name), or {}."""
    return _api()["methods"].get((cls_name, method)) or {}


def _delivered_params(cls_name):
    """{constructor parameter: the method that delivers its arrays} (the manifest params' "delivered_by":
    SmallByteLanguageModelTrainer's parameters by load_parameters, LanguageModel's by load_registry, nn3's weights by
    load_state_dict) of `cls_name` (lane r8-go-py)."""
    e = _api()["estimators"].get(cls_name) or {} if cls_name else {}
    return {p["name"]: p["delivered_by"] for p in e.get("params") or () if p.get("delivered_by")}


def input_python_names(m, name):
    """python_template.py `input_python_names`: the Python argument name(s) of C input `name` (several: X given column
    by column)."""
    given = (m.get("input_names") or {}).get(name)
    if given is None:
        return [name]
    return [given] if isinstance(given, str) else list(given)


def python_inputs(m, c_args):
    """{C input or block key: value} as the Python method's keywords: a ragged input as its items ("python_ragged":
    the values cut by the counts), X / y / sample_weight under their Python names (several names: X's columns)."""
    c_args = dict(c_args)
    for x_name, lengths in (m.get("ragged") or {}).items():
        # lane r8-go-py (round 8: "BpeTokenizer.encode_batch() got an unexpected keyword argument 'y'", 5 cases): the
        # manifest's "ragged" {X: y} (core/member_call_forms.mojo `member_call_ragged`: the C's X is the items joined, y
        # their lengths) is Python's ONE list of items (`_ragged_items`: texts / byte strings for U8, id sequences for
        # I64), under X's Python name below; y is the core's, never Python's argument
        if x_name in c_args and lengths in c_args:
            sizes = [int(c) for c in np.ravel(np.asarray(c_args.pop(lengths))).tolist()]
            flat = np.ravel(np.asarray(c_args.pop(x_name)))
            items, start = [], 0
            for size in sizes:  # driver-loop: over the ragged input's items
                part = flat[start:start + size]
                items.append(part.astype(np.uint8).tobytes() if m.get("x_dtype") == "U8" else part.astype(np.int64))
                start += size
            c_args[x_name] = items
    for name, spec in (m.get("python_ragged") or {}).items():
        counts, values = spec.get("counts"), spec.get("values")
        if counts in c_args and values in c_args:
            sizes = [int(c) for c in np.ravel(np.asarray(c_args.pop(counts))).tolist()]
            flat = np.ravel(np.asarray(c_args.pop(values))).tolist()
            items, start = [], 0
            for size in sizes:  # driver-loop: over the ragged input's items
                items.append(flat[start:start + size])
                start += size
            c_args[name] = items
    out = {}
    for key, v in c_args.items():
        if key not in ("X", "y", "sample_weight"):
            out[key] = v
            continue
        names = input_python_names(m, key)
        if len(names) == 1:
            out[names[0]] = v
            continue
        cols = np.asarray(v)
        if cols.ndim == 2 and cols.shape[1] != len(names):
            # (w17-python, conv_b.p3nlme_estimator call 31: the C's X of another column count than the Python names
            # (NonlinearMixedEffects.fit(ID, TIME, DV) given a 3-column X) has no Python spelling: Python takes each
            # column by its own name. Was cut to the first names' columns, so the call reached the core as a different
            # call and met another refusal; the call is SKIPPED with its reason)
            raise _Skipped("%s has %d columns; Python takes it as the %d columns %s one by one, so this C form has no "
                           "Python call" % (key, cols.shape[1], len(names), "/".join(names)))
        for j, n in enumerate(names):  # driver-loop: over the columns Python takes one by one
            out[n] = cols[:, j] if cols.ndim == 2 else cols
    return out


def absent_as_none(fn, given, data=None):
    """The required parameters of `fn` the case does not give, as the C leaves them: the C passes NULL / no value for
    what a case does not give (a refusal case's column check, a fit whose X is optional in the core). An array
    (`data`: the names of the method's / function's arrays; None: every parameter) is None, Python's form of an
    absent array; any other value is the runtime's not-given default object (`rt._REQUIRED`), which the generated code
    never sends, as the C sends no value for it (None would be sent as a NONE value)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    return {p.name: (None if data is None or p.name in data else rt._REQUIRED) for p in sig.parameters.values()
            if p.default is p.empty and p.name not in given and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}


def method_data(m):
    """The Python names of a method's arrays: its inputs (under their Python names) and its block arrays."""
    names = set()
    for i in m.get("inputs") or ():
        names.update(input_python_names(m, i["name"] if isinstance(i, dict) else str(i)))
    names.update(a["name"] for a in m.get("arrays") or ())
    names.update((m.get("python_ragged") or {}).keys())
    return names


def function_data(path):
    """The Python names of a function's arrays (its signature's "array" entries and its arrays)."""
    f = _api()["functions"].get(path) or {}
    names = {s["name"] for s in f.get("signature", ()) if s.get("array")}
    names.update(a["name"] for a in f.get("arrays", ()))
    names.update((f.get("python_pair") or {}).keys())
    return names


def call_with_star(fn, kwargs, star):
    """fn called with kwargs, the list under `star` (a variadic block array: Program.run(*arrays)) given positionally
    after the positional parameters before it."""
    if star is None or star not in kwargs:
        return fn(**kwargs)
    kwargs = dict(kwargs)
    items = kwargs.pop(star)
    items = list(items) if isinstance(items, list) else [items]
    lead = []
    for p in inspect.signature(fn).parameters.values():  # driver-loop: over the method's parameters
        if p.kind == p.VAR_POSITIONAL:
            break
        if p.kind == p.POSITIONAL_OR_KEYWORD and p.name in kwargs:
            lead.append(kwargs.pop(p.name))
    return fn(*lead, *items, **kwargs)


def case_y(name, fx):
    """The y of a case's fit: the fixture's class numbers as numeric labels (the core encodes them) for a classifier,
    the fixture's targets for a regressor, None for the others."""
    slot = estimator_class(name)._FIT
    if slot.inputs & rt._IN["y_codes"]:
        return np.asarray(fx["y_codes"], dtype=np.int64)
    if slot.inputs & rt._IN["y"]:
        return np.asarray(fx["y"], dtype=np.float64)
    return None


def value_of(v):
    """A case value as the user passes it: a list (an array value) as a numpy array, anything else as it is."""
    return np.asarray(v, dtype=np.float64) if isinstance(v, list) else v


def params_of(case, **extra):
    params = {k: value_of(v) for k, v in case["construct"]}
    params.update(extra)
    return params


def make(case, **extra):
    return estimator_class(case["estimator"])(**params_of(case, **extra))


def fit_on(case, X, y):
    """A new estimator of the case fitted on (X, y) as given (the labels and target-axis fits), with the case's fit
    keywords after its X-less partial fit (capi_smoke.c `case_fit_call` passes them on every fit of the case)."""
    model = make(case)
    if case.get("before_fit"):
        before_fit(model, case)
    return model.fit(X, y, **case_fit_keywords(case))


def before_fit(model, case):
    """The case's conformance_before_fit: its first stage called BY NAME (the case's `before_fit_method`, AutoARIMA's
    search), with no argument, before its fit (lane last-py: was a search of the class's slots for an X-less partial
    fit)."""
    return getattr(model, case["before_fit_method"])()


#: the fit inputs that are data; a fit naming none (VAR, AutoARIMA, ExponentialSmoothing, GEE, MixedLM, MixedGLM,
#: UnobservedComponents) takes its arrays from the constructor and is called with none, as capi_smoke.c does
_DATA_INPUTS = rt._IN["X"] | rt._IN["y"] | rt._IN["y_codes"] | rt._IN["y_labels"]


CASE_OF = {c["estimator"]: c for c in C.CASES}


def case_fit_keywords(case):
    """The keywords EVERY fit of the case passes (schema conformance_fit "keywords": OrderedRMSE's permutation), as
    the user passes them."""
    return {k: value_of(v) for k, v in case.get("fit_keywords", ())} if case else {}


def fit_case(model, X, y, **kw):
    """The case's fit in its conformance form (lane W1C-GEN `fit_form`): xy, y_only (a fit without X: a label
    transformer, a forecaster), label_counts (X a column of ones), y_column (no X: the fixture's float y, one value a
    row: KaplanMeierFitter's durations), y_pairs (X and y rows x 2 of (class number, float y): a survival forest's
    (event, time)); a fit of no data inputs with none (its arrays the constructor's); with the case's fit keywords
    and, first, its first stage by name (`before_fit_method`: AutoARIMA's search), as capi/tests/capi_smoke.c
    `case_fit_call` does. A gpu_only estimator's fit on a CPU library is
    refused in the core's words (checked), and the case's later steps are skipped."""
    case = CASE_OF.get(model._NAME)
    form = case.get("fit_form", "xy") if case else "xy"
    kw = dict(case_fit_keywords(case), **kw)
    if model._FIT is not None and not model._FIT.inputs & _DATA_INPUTS:
        # (lane last-py, adapters-last item 3) a fit of no data inputs: its arrays are the constructor's; the case
        # passes none, as capi_smoke.c `case_fit_call` does (was left unreplayed: "its fit takes neither X nor y")
        X = y = None
        form = "none"
    if case and case.get("gpu_only") and COLUMN["device"] == "cpu":
        refuses(lambda: model.fit(**kw) if X is None else (
            model.fit(X, y, **kw) if y is not None else model.fit(X, **kw)), "GPU")
        pytest.skip("gpu_only: %s's fit is refused on a CPU library (checked)" % model._NAME)
    if case and case.get("before_fit"):
        before_fit(model, case)
    fit_in = model._FIT.inputs if model._FIT is not None else 0
    if (form == "xy" and fit_in & rt._IN["no_x"] and not fit_in & rt._IN["X"]
            and fit_in & (rt._IN["y"] | rt._IN["y_codes"])):
        # (audit fix-py-conf: capi_smoke.c `case_fit` (lanes SFIX-BIO, audit-p3-m-prep): a fit with NO X input passes no
        # X, and a y of values as ONE series of the fixture's rows (1 x rows: the forecasters' "y:F32[s,o]"); a label
        # transformer's codes alone. This runner passed the fixture's X into y's place (ARIMA.fit(y, exog): "Expected a
        # 2D array for X, got a 1D array"), then X by its C name: GARCH, ARIMA, the Theta / ETS / Croston forecasters'
        # digest cases)
        form = "y_only"
    if (form == "xy" and fit_in & rt._IN["X"] and fit_in & rt._IN["y"] and not fit_in & rt._IN["y_codes"]
            and case and case.get("fixture") == "series_times" and y is not None):
        # (capi_smoke.c: a forecaster taking its times beside the series, fixture series_times (ProphetForecaster), reads
        # y series-major, 1 x rows, X the rows' times)
        y = np.asarray(y).reshape(1, -1)
    if form == "none":
        return model.fit(**kw)
    if form in ("y_column", "y_pairs"):
        fx = C.FIXTURES[case["fixture"]]
        values = np.asarray(fx["y"], dtype=np.float64)
        if form == "y_column":
            return model.fit(values, **kw)
        pairs = np.stack([np.asarray(fx["y_codes"], dtype=np.float64), values], axis=1)
        return model.fit(as_x(model._FIT, X), pairs, **kw)
    if form == "y_only":
        slot = model._FIT
        if not slot.inputs & (rt._IN["y_codes"] | rt._IN["y_labels"]):
            y = np.asarray(y).reshape(1, -1)  # a forecaster's series-major y: ONE series of the fixture's rows
        return model.fit(y, **kw)
    if form == "label_counts":
        X = np.ones((np.asarray(X).shape[0], 1))
    X = as_x(model._FIT, X)
    # lane fix-py-conf: X and y under the fit's Python names (`python_inputs`: NonlinearMixedEffects.fit(ID, TIME, DV)
    # column by column; the causal learners' fit(X, treatment, y) / fit(X, T, Y), where a positional y landed on the
    # treatment: "got multiple values for argument 'T'"; MultiLabelBinarizer.fit(y) of label sets, its ragged form)
    c_args = {"X": X} if y is None else {"X": X, "y": y}
    m = api_method(model._NAME, model._FIT.name.decode())
    return model.fit(**python_inputs(m, c_args), **kw)


def as_x(slot, X):
    """X as the method takes it: a method of rank-3 X (MOJOLEARN_INPUT_X3) reads the fixture as n sequences of cols
    steps of one feature (capi/tests/capi_smoke.c case_fit_of, lane PASS2-WIRE)."""
    if slot is not None and slot.inputs & rt._IN["x3"]:
        X = np.asarray(X)
        return X.reshape(X.shape[0], X.shape[1], 1)
    return X


def slots_of(name):
    key = name.encode("utf-8")
    return [s for s in gen._METHODS if s.estimator == key]


OP_FIT = 3  # capi/mojolearn_core.h MOJOLEARN_OP_FIT (fit, fit_predict, fit_transform)


def first_call(model, X):
    """The first offered call of a fitted estimator with a rows output (a call-stage refusal is raised there)."""
    for s in slots_of(model._NAME):
        if s.op in (OP_FIT, rt.OP_PARTIAL_FIT) or s.output != rt._OUT["rows"] or not s.inputs & rt._IN["X"]:
            continue
        return getattr(model, s.name.decode())(as_x(s, X))
    pytest.fail("%s offers no call" % model._NAME)


def refuses(fn, text):
    """fn() raises the core's refusal containing `text` (the class word and the message, unchanged)."""
    with pytest.raises(Exception) as info:
        fn()
    got = rt.core_text(info.value)
    assert text in got, "expected %r, got %r" % (text, got)


IDS = [c["estimator"] for c in C.CASES]


# ---- the cases


def test_cases_are_of_the_package_schema():
    from mojolearn_capi import _generated_constants as K
    assert C.CONFORMANCE_SCHEMA_HASH == K.SCHEMA_HASH


@pytest.mark.parametrize("case", C.CASES, ids=IDS)
def test_constructs_and_refuses_as_the_core_does(case):
    fx = C.FIXTURES[case["fixture"]]
    X = fixture_x(case["fixture"])
    y = case_y(case["estimator"], fx)
    assert isinstance(make(case), rt._Estimator)
    if case["param"] is None:
        return  # a served estimator with no generic refusal: its other cases replay
    bad = {case["param"]: value_of(case["value"])}
    if case["stage"] == "construct":
        refuses(lambda: make(case, **bad), case["text"])
    elif case["stage"] == "call":
        model = fit_case(make(case, **bad), X, y)
        refuses(lambda: first_call(model, X), case["text"])
    else:
        refuses(lambda: fit_case(make(case, **bad), X, y), case["text"])


@pytest.mark.parametrize("name,why", C.SKIPPED, ids=[n for n, _ in C.SKIPPED])
def test_an_estimator_the_c_path_does_not_serve_is_refused_by_name(name, why):
    if why not in ("c_pending", "unrouted"):
        pytest.skip("not offered in Python: %s" % why)
    with pytest.raises(Exception):
        _construct_by_name(name)


def _construct_by_name(name):
    """A state of estimator `name` made by name with no Python class (the core refuses a name the C path does not serve
    in its words). Test tooling (lane thin3-core: moved here from the runtime, where nothing else called it)."""
    family, state = rt.c_int64(-1), rt.c_int64(0)
    rc = rt._new_with_handles(name.encode("utf-8"), 0, None, None, None, None, None, None, None,
                              rt.byref(family), rt.byref(state))
    if rc:
        rt._raise("estimator_new", rc)
    rt._member_free(family.value, state.value)
    return state.value


UNREPLAYED = getattr(C, "UNREPLAYED", [])


@pytest.mark.parametrize("name,why", UNREPLAYED, ids=[n for n, _ in UNREPLAYED])
def test_a_served_case_this_runner_leaves_says_why(name, why):
    """A served estimator whose case this runner cannot replay (its data in LEFT_CASES): its class is generated (it is
    served), then the test is skipped with its reason, never silently dropped."""
    assert issubclass(estimator_class(name), rt._Estimator)
    pytest.skip(why)


@pytest.mark.parametrize("case", C.CASES, ids=IDS)
def test_unknown_fit_keyword(case):
    X = fixture_x(case["fixture"])
    y = case_y(case["estimator"], C.FIXTURES[case["fixture"]])
    refuses(lambda: fit_case(make(case), X, y, bogus=True), case["unknown_keyword"])


@pytest.mark.parametrize("case", [c for c in C.CASES if c["labels"]], ids=[c["estimator"] for c in C.CASES
                                                                           if c["labels"]])
def test_labels_go_to_the_core_as_they_are(case):
    fx = C.FIXTURES[case["fixture"]]
    X = as_x(estimator_class(case["estimator"])._FIT, fixture_x(case["fixture"]))
    codes = np.asarray(fx["y_codes"])
    # numeric labels: the core encodes them, predicts them back in their dtype and keeps classes_
    for labels in (codes.astype(np.float64) * 10, codes.astype(np.int32) * 10):
        model = fit_on(case, X, labels)
        # (lane fix-py-conf: classes_ is the schema's presented container: an array, or a list where the schema says
        # "container": "list", the old package's form (ExtraTreesClassifier, GaussianProcessClassifier; schema commit
        # 8ae8f4c5be); the dtype is an array's)
        assert np.asarray(model.classes_).tolist() == [0, 10]
        if isinstance(model.classes_, np.ndarray):
            assert model.classes_.dtype == labels.dtype
        else:
            # (audit fix-py-conf: a list's items keep the labels' kind, integers for integer labels, floats for floats;
            # the list form was left unchecked, where 10.0 == 10 would pass)
            kind = (int, np.integer) if labels.dtype.kind in "iu" else (float, np.floating)
            assert all(isinstance(c, kind) and not isinstance(c, bool) for c in model.classes_), model.classes_
        p = model.predict(X)
        assert p.dtype == labels.dtype
        assert set(np.unique(p).tolist()) <= {0, 10}
        if hasattr(model, "score"):
            assert model.score(X, labels) == pytest.approx(float(np.mean(p == labels)))
    # another numeric dtype is copied once into int64 and encoded by the core
    model = fit_on(case, X, codes.astype(np.int8))
    assert np.asarray(model.classes_).tolist() == [0, 1]
    # text labels: packed once, classes_ in code-point order, predict mapped through classes_
    text = np.where(codes == 0, "zeta", "alpha")
    model = fit_on(case, X, text)
    assert list(model.classes_) == ["alpha", "zeta"]
    p = model.predict(X)
    assert set(p.tolist()) <= {"alpha", "zeta"}
    if hasattr(model, "score"):
        assert model.score(X, text) == pytest.approx(float(np.mean(p == text)))
    # a list of str is the same labels
    model = fit_on(case, X, text.tolist())
    assert list(model.classes_) == ["alpha", "zeta"]


@pytest.mark.parametrize("case", [c for c in C.CASES if c["targets"] > 0], ids=[c["estimator"] for c in C.CASES
                                                                                if c["targets"] > 0])
def test_a_target_axis(case):
    fx = C.FIXTURES[case["fixture"]]
    X = as_x(estimator_class(case["estimator"])._FIT, fixture_x(case["fixture"]))
    y = np.asarray(fx["y"], dtype=np.float64)
    Y = np.stack([y, 2 * y], axis=1)
    model = fit_on(case, X, Y)
    if hasattr(model, "predict"):
        assert model.predict(X).shape == (fx["rows"], 2)
    if "intercept_" in model._ATTRIBUTE_NAMES:
        assert np.asarray(model.intercept_).size == 2


@pytest.mark.parametrize("split", getattr(C, "SPLIT_CASES", []),
                         ids=[s["estimator"] for s in getattr(C, "SPLIT_CASES", [])])
def test_split_outputs(split):
    """Lane adapter-split-key: a fit on rows x outputs labels answers the split method (split_by_attribute) as one
    (rows, k_j) array per output, k_j the core's per-output counts; the parts are the whole answer's columns in turn."""
    X = np.asarray(split["x"], dtype=np.float64).reshape(split["rows"], split["cols"])
    Y = np.asarray(split["y"], dtype=np.float64).reshape(split["rows"], split["outputs"])
    nested = split.get("nested")
    if nested is not None:
        # lane fault-arms (2026-12-09): a META made from a nested base (MultiOutputClassifier(estimator=...)): the base
        # made first and handed over (the core clones it at construction)
        param, base_class = nested
        model = estimator_class(split["estimator"])(**{param: estimator_class(base_class)()}).fit(X, Y)
    else:
        model = estimator_class(split["estimator"])().fit(X, Y)
    parts = getattr(model, split["method"])(X)
    assert isinstance(parts, list) and len(parts) == split["outputs"]
    assert [p.shape for p in parts] == [(split["rows"], k) for k in split["counts"]]
    if not split.get("whole", True):
        return  # a META fits a 2-D label matrix only: no one-output answer to compare
    # one output: the whole (rows, k) array, no cut
    whole = estimator_class(split["estimator"])().fit(X, Y[:, 0])
    assert getattr(whole, split["method"])(X).shape == (split["rows"], split["counts"][0])


@pytest.mark.parametrize("case", C.CASES, ids=IDS)
def test_digest_device_and_numeric_mode(case):
    fx = C.FIXTURES[case["fixture"]]
    X = fixture_x(case["fixture"])
    y = case_y(case["estimator"], fx)
    if case["digest"] and COLUMN["numeric_mode"] == "fast":
        refuses(lambda: fit_case(make(case), X, y).fitted_digest(), "digest_ exists in identical mode only")
        refuses(lambda: fit_case(make(case), X, y).fitted_training_digest(), "digest_ exists in identical mode only")
    elif case["digest"]:
        first = fit_case(make(case), X, y)
        second = fit_case(make(case), X, y)
        a, b = first.fitted_digest(), second.fitted_digest()
        assert len(a) == 64 and all(ch in "0123456789abcdef" for ch in a)
        assert a == b
        # training_digest_ (lane M-DIGEST): the training records, under "<class>#training": never digest_'s string
        ta, tb = first.training_digest_, second.training_digest_
        assert len(ta) == 64 and all(ch in "0123456789abcdef" for ch in ta)
        assert ta == tb and ta != a
    dev = case["device"]
    if dev is not None:
        assert isinstance(make(case, **{dev["param"]: COLUMN["device"]}), rt._Estimator)
        other = "gpu" if COLUMN["device"] == "cpu" else "cpu"
        text = dev["on_cpu"] if COLUMN["device"] == "cpu" else dev["on_gpu"]
        if dev["stage"] == "construct":
            refuses(lambda: make(case, **{dev["param"]: other}), text)
        else:
            refuses(lambda: fit_case(make(case, **{dev["param"]: other}), X, y), text)
    md = case["mode"]
    if md is not None:
        other = "identical" if COLUMN["numeric_mode"] == "fast" else "fast"
        if COLUMN["numeric_mode"] == "fast" and md["stage"] == "call":
            model = fit_case(make(case, **{md["param"]: other}), X, y)
            refuses(lambda: first_call(model, X), md["on_fast"])
        elif COLUMN["numeric_mode"] == "fast":
            refuses(lambda: fit_case(make(case, **{md["param"]: other}), X, y), md["on_fast"])
        else:
            # an identical library answers `fast` with its identical kernels: the fit runs
            assert isinstance(fit_case(make(case, **{md["param"]: other}), X, y), rt._Estimator)


# ---- the function cases


def python_path(path):
    """lane owed-py: the function's path as Python holds it: "<Alias>.<name>" of a public alias class (the manifest's
    alias_of + public_alias: LanguageModelTrainer IS SmallByteLanguageModelTrainer in Python) is the target class's
    method, "<Target>.<name>" (the template attaches only the target's; python_template.py `python_functions`)."""
    cls, dot, leaf = path.partition(".")
    e = _api()["estimators"].get(cls) if dot else None
    if e and e.get("alias_of") and e.get("public_alias") and (e["alias_of"] + "." + leaf) in _api()["functions"]:
        return e["alias_of"] + "." + leaf
    return path


def function_of(path):
    obj = ml
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


_NP_DTYPES = {"F32": np.float32, "F64": np.float64, "I32": np.int32, "I64": np.int64, "U8": np.uint8,
              "U32": np.uint32, "I8": np.int8,
              # lane arrow-y: the manifest's DATETIME_NS (resample's datetime array): int64 nanoseconds, 8 bytes
              "DATETIME_NS": np.dtype("datetime64[ns]"),
              # lane r8-cpp-rust: BOOL (tanimoto_similarity's X), numpy's one-byte bool: the case format's every dtype
              "BOOL": np.bool_,
              # w12-audit (conformance_cases.py DTYPES "F16", the Go / Rust / Lean / C++ / Mojo runners' rule): a float16
              # array is written as its VALUES; numpy's float16 rounds each float64 once, to nearest even (no float32
              # step), and the runtime passes it as MOJOLEARN_DTYPE_F16
              "F16": np.float16}
# ABI 11: a complex array's data are its (re, im) parts interleaved (rows / cols / shape count ELEMENTS)
_COMPLEX = {"C64": (np.float32, np.complex64), "C128": (np.float64, np.complex128)}
try:  # a BF16 array's data are its bit patterns; numpy has no bfloat16, ml_dtypes does (the runtime takes its dtype)
    import ml_dtypes as _ml_dtypes
except ImportError:
    _ml_dtypes = None
# the dtype word of an expectation -> the numpy dtype a returned array has (TEXT: str values)
_EXPECT_DTYPES = dict(_NP_DTYPES, C64=np.complex64, C128=np.complex128)


def case_array(a):
    """One case array as the user passes it: numpy of its dtype in its shape ("shape" for any rank, else rows x cols,
    cols 0 a vector); TEXT a numpy str array; C64 / C128 from their interleaved parts; BF16 from its bit patterns."""
    dtype = a["dtype"]
    if dtype == "TEXT":
        # (w17-python: an empty TEXT array is a str array, never numpy's float64 default for [])
        return np.asarray(list(a["data"])) if a["data"] else np.asarray([], dtype=str)
    if dtype in _COMPLEX:
        part, whole = _COMPLEX[dtype]
        arr = np.asarray([float(x) for x in a["data"]], dtype=part).view(whole)
    elif dtype == "BF16":
        arr = np.asarray(a["data"], dtype=np.uint16).view(_ml_dtypes.bfloat16)
    else:
        arr = np.asarray([float(x) if isinstance(x, str) else x for x in a["data"]], dtype=_NP_DTYPES[dtype])
    if a.get("shape") is not None:
        return arr.reshape(tuple(a["shape"]))
    return arr.reshape(a["rows"], a["cols"]) if a.get("cols", 0) else arr


def case_arrays(case, path, read=None):
    """The case's arrays as the function's arguments (`read` makes each, `case_array` by default): a key given once its
    array; a key REPEATED, the items of an ARRAY LIST in order (a list); "<list>.<name>" an item of a named ARRAY LIST
    or of a "per_key" dict (a dict {name: array}). A "per_key" array given under its own key is that one array, as the
    C passes it (w5-python: bayes.rhat's data was sent as a list of one array, "got shape (1, 2, ...)")."""
    read = read or case_array
    lists = slot_of(path).lists
    out = {}
    for a in case.get("arrays") or ():
        key = a["key"]
        head, dot, name = key.partition(".")
        if dot and lists.get(head) in ("named", "per_key"):
            out.setdefault(head, {})[name] = read(a)
        elif lists.get(key) not in (None, "per_key"):
            out.setdefault(key, []).append(read(a))
        else:
            out[key] = read(a)
    return out


def python_function_args(path, kwargs):
    """lane fix-py-conf: a function case's C arguments in the Python function's form, by the manifest's rules for it
    (never per case): "python_pair" (portfolio's weight_bounds=(lower, upper)), "python_shards" (ordered_sum_gradients'
    parts as a list of shards, cut by shard_tensors' counts), an array's "python_tuple" (minimize's args=(...))."""
    f = _api()["functions"].get(path) or {}
    kwargs = dict(kwargs)
    for whole, (lo, hi) in (f.get("python_pair") or {}).items():
        if lo in kwargs or hi in kwargs:
            kwargs[whole] = (kwargs.pop(lo, None), kwargs.pop(hi, None))
    # (w5-python: the manifest states "python_shards" on its list array, ordered_sum_gradients' parts; was read at the
    # function's top only, so shard_tensors reached Python's def: "unexpected keyword argument 'shard_tensors'")
    shards = f.get("python_shards") or next(
        (a["python_shards"] for a in f.get("arrays", ()) if a.get("python_shards")), None)
    listed = next((a["name"] for a in f.get("arrays", ()) if a.get("list") and a["name"] in kwargs), None) \
        if shards else None
    if shards and (shards.get("counts") in kwargs or listed is not None):
        # (w10-python: no counts given is the C form's "shard_tensors None, one tensor per shard", ordered_sum_gradients'
        # second case: each array its own shard; the list of arrays was passed whole and refused by the shards layout)
        flat = (kwargs[listed] if isinstance(kwargs[listed], list) else [kwargs[listed]]) if listed is not None else []
        counts = ([int(c) for c in np.ravel(np.asarray(kwargs.pop(shards["counts"]))).tolist()]
                  if shards.get("counts") in kwargs else [1] * len(flat))
        if listed is not None:
            cut, start = [], 0
            for c in counts:  # driver-loop: over the shards
                cut.append(list(flat[start:start + c]))
                start += c
            kwargs[listed] = cut
    kw_to = f.get("python_kwargs_to")
    if kw_to and hasattr(kwargs.get(kw_to["param"]), "get_params"):
        # (w5-python: the C's state param that Python spells as its class's keywords, rank_genes_groups' estimator ->
        # Scanpy's **kwds: the state's own parameters as those keywords; was passed as estimator= and refused by
        # LogisticRegression's constructor, "unexpected keyword argument 'estimator'")
        kwargs.update(kwargs.pop(kw_to["param"]).get_params(deep=False))
    tuples = {}
    for a in f.get("arrays", ()):  # driver-loop: over the function's arrays (a few)
        pt = a.get("python_tuple")
        if pt and a["name"] in kwargs:
            tuples.setdefault(pt["param"], {})[int(pt["item"])] = kwargs.pop(a["name"])
    for param, items in tuples.items():
        kwargs[param] = tuple(items.get(i) for i in range(max(items) + 1))
    return kwargs


def parts_left(path, fn, kwargs):
    """Why a case is LEFT for Python, or None: it gives the C parts ("part_of" / "adapter_filled": pharmacometrics.
    simulate's term_shapes of terms, digest's items of its value) of a value the Python function takes whole, which
    the adapter fills in."""
    f = _api()["functions"].get(path) or {}
    try:
        taken = set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return None
    # (w5-python: a param too, digest's structure, "adapter_filled": "value"; was the arrays only, so digest(structure=..)
    # was called and refused "unexpected keyword argument 'structure'")
    for a in tuple(f.get("arrays", ())) + tuple(f.get("params", ())):
        whole = a.get("part_of") or a.get("adapter_filled")
        if whole and a["name"] in kwargs and a["name"] not in taken:
            return "the case gives %s, a part of the value %s Python takes whole" % (a["name"], whole)
    return None


def function_kwargs(fn, path, case):
    """A function case's keywords as the Python function takes them (`python_function_args`), a required argument the
    case does not give None (the C passes NULL for it: a refusal case giving nothing, parallel_classical's column
    refusal); or the reason the case is LEFT (`parts_left`)."""
    kwargs = python_function_args(path, dict(case_arrays(case, path), **case_values(case)))
    why = parts_left(path, fn, kwargs)
    if why:
        return why
    star = slot_of(path).star
    kwargs.update({k: v for k, v in absent_as_none(fn, kwargs, function_data(path)).items() if k != star})
    return kwargs


def call_function(fn, path, kwargs):
    """The function called as the user calls it: an ARRAY LIST taken as *args (train_test_split(*arrays)) positional."""
    star = slot_of(path).star
    if star is not None and star in kwargs:
        rest = dict(kwargs)
        return fn(*rest.pop(star), **rest)
    return fn(**kwargs)


#: parity-api audit (2026-12-09): a case text naming a repository file or output directory ("src/..." or "build/...":
#: lm_corpus.prepare's corpus, rank file and cache in capi/tests/conformance.cases) is relative to the
#: repository root (this file is two levels below it), and pytest may run anywhere: it is resolved against the root
#: (`REPO`, defined with the case file's reader above)


def repository_text(text):
    return str(REPO / text) if isinstance(text, str) and text.startswith(("src/", "build/")) else text


def case_values(case):
    out = {}
    for v in case.get("values", []):
        kind = v["kind"]
        # a bool carries its value in "integer" (gen_function_schema.py; kpss_test return_statistic): reading only
        # "number" passed False for every bool (lane FIX-TEMPLATES)
        out[v["key"]] = (None if kind == "None" else v.get("integer") if kind == "int" else
                         bool(v.get("integer") or v.get("number")) if kind == "bool" else
                         repository_text(v.get("text")) if kind == "str" else
                         tuple(v.get("tuple", ())) if kind == "numbers" else
                         list(v.get("texts", ())) if kind == "texts" else  # ABI 11: TEXTS, a list of str
                         np.asarray(v.get("integers", ()), dtype=np.int64) if kind == "integers" else  # exact int64
                         v.get("number"))
    return out


_CASE_KINDS = {"int", "float", "bool", "str", "None", "numbers", "texts", "integers"}  # gen_function_schema.py


def case_left(case):
    """Why this runner cannot pass a function case as given (an array dtype or a value kind it has no form for), or
    None (lane FIX-TEMPLATES; W2: every ABI 11 dtype has a form, BF16 when ml_dtypes is importable)."""
    for a in case.get("arrays", []):
        dtype = a.get("dtype")
        if dtype == "BF16" and _ml_dtypes is None:
            return "the array %s is BF16 and ml_dtypes (numpy's bfloat16) is not installed" % a.get("key")
        if dtype not in _NP_DTYPES and dtype not in _COMPLEX and dtype not in ("TEXT", "BF16"):
            return "the array %s has dtype %s" % (a.get("key"), dtype)
    for v in case.get("values", []):
        if v.get("kind") not in _CASE_KINDS:
            return "the value %s has kind %s" % (v.get("key"), v.get("kind"))
    return None


def expected_of(out, name, path):
    """The returned value an expectation names: an output itself, or an item of a list / per-item output (a field
    "<output>_<i>" or "<list>_<output>_<i>" is item i; a named list's field its item by name)."""
    if isinstance(out, dict) and name in out:
        return out[name]
    if "." in name:
        # lane r8-go-py (round 8: "returns no output members.0", float() of a dict for "graph.indptr", 10 cases): the
        # spec's DOTTED NAME (docs/plans/CONFORMANCE_MEMBER_CASES.md section 5, function_smoke.c reads the RESULT field
        # of that name): the first part an output (the one output when Python answers it alone), then list items by
        # number and a sparse / record value's parts by name (`_walk_dotted`)
        walked = _walk_dotted(out if isinstance(out, dict) else {name.partition(".")[0]: out}, name)
        if walked is not _NOT_FOUND:
            return walked
    if not isinstance(out, dict):
        return out
    slot = slot_of(path)
    for output, prefix in slot.list_outputs.items():
        value = out.get(output)
        if value is None:
            continue
        if isinstance(value, dict) and name in value:
            return value[name]
        for p in (prefix, output + "_"):
            rest = name[len(p):] if name.startswith(p) else ""
            if rest.isdigit() and int(rest) < len(value):
                return value[int(rest)]
    raise AssertionError("%s returns no output %s" % (path, name))


def as_text(got):
    """A TEXT output as one str (its values joined by NUL when it holds several)."""
    if isinstance(got, (bytes, bytearray)):
        return got.decode("utf-8")
    if isinstance(got, str):
        return got
    return "\0".join(str(v) for v in np.ravel(np.asarray(got, dtype=object)).tolist())


def _flat_answer(got):
    """An answer as one array: itself, or a nested / ragged answer (the core's nested tuple and list answers: a
    list of rows of different lengths) its elements in order, as the C runner reads the RESULT's elements (lane
    fix-py-conf: np.asarray refused it, "setting an array element with a sequence")."""
    if isinstance(got, (list, tuple)):
        try:
            a = np.asarray(got)
            if a.dtype != object:
                return a
        except ValueError:
            pass
        parts = [np.ravel(_flat_answer(item)) for item in got]
        return np.concatenate(parts) if parts else np.asarray([], dtype=np.float64)
    return np.asarray(got)


def same(got, want, tolerance):
    """function_smoke.c's comparison of a function case's values: the same count; a "nan" word matches any NaN (its
    sign and payload are not the case's; lane mrun2-py, as lane cases2 made the C); tolerance 0 the same float64 bits;
    an infinity exactly; else |got - want| <= tolerance (absolute, as the C; was numpy allclose with rtol = tolerance
    too, looser than the reference)."""
    got = _flat_answer(got)
    if np.iscomplexobj(got):
        # a complex output against its expectation's (re, im) parts, interleaved
        got = np.stack([got.real, got.imag], axis=-1)
    if got.dtype.kind == "M":
        got = got.view(np.int64)  # (lane arrow-y: a DATETIME_NS output against its expectation's nanoseconds)
    got = np.ravel(np.asarray(got, dtype=np.float64)).tolist()
    want = [float(x) for x in want]
    if len(got) != len(want):
        return False
    for g, w in zip(got, want):
        if math.isnan(w):
            good = math.isnan(g)
        elif tolerance == 0:
            good = struct.pack("<d", g) == struct.pack("<d", w)
        elif math.isinf(w):
            good = g == w
        else:
            good = abs(g - w) <= tolerance
        if not good:
            return False
    return True


def _public_attrs(obj):
    """An answer's instance attributes not starting with "_" (None when it has none)."""
    d = {k: v for k, v in (getattr(obj, "__dict__", None) or {}).items() if not k.startswith("_")}
    return d or None


def same_twice(a, b):
    """Two answers of the same call are the same value (a process-state-free function answers the same bits twice):
    arrays of one dtype and shape with the same bytes; a TEXT, a number (the same float64 bits; NaN its own),
    None, a dict / list / tuple / object item for item; a state (a new handle each call) of the same class."""
    if a is None or b is None:
        return a is b
    if isinstance(a, rt._Estimator) or isinstance(b, rt._Estimator):
        return type(a) is type(b)
    if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)):
        return a == b
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same_twice(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        # (lane owed-py: a kept answer's private `_held` RESULT is a new handle per call, like a state's: its public
        # attributes are compared)
        return (isinstance(b, (list, tuple)) and len(a) == len(b) and all(same_twice(x, y) for x, y in zip(a, b))
                and same_twice(_public_attrs(a), _public_attrs(b)))
    if isinstance(a, (np.ndarray, np.generic)):
        x, y = np.asarray(a), np.asarray(b)
        if x.dtype != y.dtype or x.shape != y.shape:
            return False
        if x.dtype.kind in "USO":
            return same_twice(x.tolist(), y.tolist())
        return np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes()
    if isinstance(a, (bool, int)):
        return type(a) is type(b) and a == b
    if isinstance(a, (float, complex)):
        if not isinstance(b, (float, complex)):
            return False
        return struct.pack("<2d", complex(a).real, complex(a).imag) == struct.pack("<2d", complex(b).real,
                                                                                     complex(b).imag)
    if isinstance(a, rt._ResultObject):
        return type(a) is type(b) and same_twice(_result_object_fields(a), _result_object_fields(b))
    if hasattr(a, "__dict__"):
        return type(a) is type(b) and same_twice(dict(vars(a)), dict(vars(b)))
    return a == b


def slot_of(path):
    """The function's slot (its outputs' names, its JSON outputs)."""
    from mojolearn_capi import _generated_functions as gf
    return getattr(gf, "_F_" + "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in path))


def by_name(path, out, wanted=()):
    """A function's return as {output name: value} for the expectations (lane A3-PYTHON: a function returns its
    outputs as the Python function does: one itself, several a tuple of those present, a result object by attribute):
    a tuple of every output is read by position; a shorter one holds the outputs present, in order."""
    slot = slot_of(path)
    names = slot.out_names
    if slot.star is not None:
        # *arrays: the per-item outputs item by item (one array of one output: that array itself)
        per = [n for n in names if n in slot.list_outputs]
        flat = out if isinstance(out, list) else [out]
        return {n: flat[j::len(per)] for j, n in enumerate(per)}
    # lane fix-py-conf: a result object, a namespace, a record (a dict) or a tuple-bunch is read by its fields' names
    # (was: every result that is no tuple went under the FIRST output's name, so the others were "no output" and the
    # first was compared as the whole object: "float() argument must be ... not 'CSIResult'", optimize.linprog's x of
    # shape ())
    if isinstance(out, rt._ResultObject):
        return _result_object_fields(out)
    if isinstance(out, rt._Record):
        return _record_fields(slot, out)
    if isinstance(out, types.SimpleNamespace):
        return dict(vars(out))
    # w2-python: the outputs Python ANSWERS (the runtime's `_function_call_body` drop): the sizes outputs the core cut
    # another by and the result words leave the answer, so a single answered output is the answer itself, whatever its
    # form (butina's tuple of tuples, a SparseOutput); was zipped with the function's every output name, so
    # members.0 read item 0 of members' first cluster ("same(1, [1.0, 0.0])") and graph.indptr found no graph
    answered = _answered_names(slot)
    zipped = slot.fn_forms.get("python_zip")
    if zipped and isinstance(out, list):
        # (a "python_zip" answer, default_folds' [(train, test), ...], supported_ops' [(op, subset), ...]: each zipped
        # output its items in order, as the C reads "<output>.<j>")
        cols = list(zip(*out)) if out else [()] * len(zipped)
        fields = {n: list(c) for n, c in zip(zipped, cols)}
        # (w5-python: the answer holds the zipped outputs only, so another output the case reads is the one thing the
        # list states besides them, its length: supported_ops' count, "the number of pairs (Python's list length)")
        fields.update((n, len(out)) for n in wanted if n in names and n not in fields)
        return _with_words(slot, fields, wanted)
    record = isinstance(out, tuple) and hasattr(out, "_fields")
    # (w5-python: a ONE-output function's answer is that output whatever its form, by its name: shared_neighbors_graph's
    # SparseOutput (was read by its fields, so graph.indptr found "graph" = its data), numeric_profile_measured's {}
    # (was the dict of outputs itself, so "returns no output value"), a tuple (was zipped: its item 0 the output)
    if len(answered) == 1 and not (record and set(out._fields) & set(names)):
        return _with_words(slot, {answered[0]: out}, wanted)
    if isinstance(out, tuple) and hasattr(out, "_fields"):
        # a named tuple (a tuple-bunch's other outputs are its attributes too: scipy's KstestResult)
        # (w2-python: its items by position under `_fields`; lu_factor's kept LUPair (lu, piv) names its items so but
        # holds them as a tuple only: getattr raised "'LUPair' object has no attribute 'lu'")
        d = dict(zip(out._fields, out))
        d.update((k, v) for k, v in getattr(out, "__dict__", {}).items() if not k.startswith("_"))
        for n, v in zip(names, out):
            d.setdefault(n, v)
        return d
    if isinstance(out, tuple):
        # (lane owed-py: a shorter tuple holds the outputs that exist for these values, in order: named by the outputs
        # the case expects when they are as many, qr(mode='raw')'s (h, tau); was zipped from the first names)
        # (w2-python: zipped with the ANSWERED outputs: a sizes output or a result word is no item of the tuple)
        present = [n for n in answered if n in wanted]
        return _with_words(slot, dict(zip(present if len(out) < len(answered) and len(present) == len(out)
                                          else answered, out)), wanted)
    bunch = slot.fn_forms.get("python_bunch")
    if bunch and len(names) > 1:
        # (lane owed-py: a tuple-bunch whose other fields do not exist for these values answers its one field itself,
        # numpy's svd(compute_uv=False) S: that field is the one the case expects among the bunch's)
        named = [n for n in bunch["tuple"] if n in wanted]
        if len(named) == 1:
            return {named[0]: out}
    shown = [n for n in names if not slot.forms.get(n, {}).get("python_hidden")]
    if len(names) == 1 or len(shown) == 1:
        # (lane owed-py: one output Python shows, the others "python_hidden": solve's x)
        return out if len(names) == 1 else {shown[0]: out}
    if isinstance(out, dict):
        return out
    if not isinstance(out, (str, bytes, list, int, float, complex, np.ndarray, np.generic)) and out is not None \
            and any(hasattr(out, n) for n in names):
        # a record class's object (lowbit.BF16Weight): its outputs as its attributes
        return {n: getattr(out, n) for n in names if hasattr(out, n)}
    # w2-python: ONE value of a function of several outputs that exist for some values only (the runtime answers the
    # outputs present: signal.butter(output='sos') its sos, dpss one window) is the one the case expects among them
    named = [n for n in answered if n in wanted]
    if len(named) == 1:
        return _with_words(slot, {named[0]: out}, wanted)
    # (a function of no visible output, parallel_classical.fit_arima answering its estimator: the one answer unnamed;
    # names[0] raised IndexError)
    return {names[0]: out} if names else {"": out}


def _record_fields(slot, rec):
    """A result class's answer (`rt._Record`) as {output name: value}: its own fields, and each part's (osqp's
    results.info) fields under the outputs they hold, by the class spec's mapping (w5-python: solve_qp's status_val is
    info.status_val; was the record's top fields only, "no output status_val (answers digest_, info, ...)")."""
    fields = dict(rec)
    spec = slot.result_class or ("", None, ())
    for attribute, _part, mapping in spec[2]:
        part = rec.get(attribute)
        if part is not None:
            fields.update((output, part.get(py)) for py, output in mapping)
    return fields


def _answered_names(slot):
    """The outputs a function's Python answer holds, in order: its outputs less the sizes outputs the core cuts another
    by and the result words (the runtime's `_function_call_body` drop: `sizes_outputs`, forms' "result_word")."""
    gone = set(slot.sizes_outputs)
    gone.update(form["result_word"] for form in slot.forms.values() if form.get("result_word"))
    return [n for n in slot.out_names if n not in gone]


def _with_words(slot, fields, wanted):
    """`fields` with each RESULT WORD the case expects (catboost_auto_learning_rate's has_rate) read from the answer
    as Python states it: the output it marks is present (1) or None (0), the runtime's reading of the word (w2-python;
    "returns no output has_rate")."""
    for name, form in slot.forms.items():
        word = form.get("result_word")
        if word and word in wanted and word not in fields:
            fields[word] = 0.0 if fields.get(name) is None else 1.0
    return fields


FUNCTION_CASES = [f for f in C.FUNCTION_CASES if not f.get("skip")]


@pytest.mark.parametrize("entry", FUNCTION_CASES, ids=[f["function"] for f in FUNCTION_CASES])
def test_function_cases(entry):
    # (lane owed-py: an alias class's method is its target's in Python, `python_path`)
    held = python_path(entry["function"])
    fn = function_of(held)
    assert fn is not None, "%s is served by the core and not generated" % entry["function"]
    if entry.get("owes_case") or not entry.get("cases"):
        pytest.skip("the function's lane owes an inline case (capi/tests/conformance.cases)")
    left = []
    for case in entry["cases"]:
        if not _member_column_matches(case.get("column")):
            # (w5-python: a case of another column, function_gpu_cases_*'s "gpu_fast_cuda_hip", runs on that column only,
            # as function_cases_load.h `fcl_column`; was run on every column: linalg.matmul's float64 GEMM on the CPU)
            continue
        why = case_left(case)
        if why:
            # lane FIX-TEMPLATES: a case this runner cannot pass is LEFT with its reason (the R runner's rule: the
            # others replay, the test is then skipped with every reason)
            left.append("%s: %s" % (case.get("source") or "", why))
            continue
        path = held
        kwargs = function_kwargs(fn, path, case)
        if isinstance(kwargs, str):
            left.append("%s: %s" % (case.get("source") or "", kwargs))
            continue
        if case.get("refusal"):
            refuses(lambda: call_function(fn, path, kwargs), case["refusal"])
            continue
        wanted = tuple(e["name"] for e in case.get("expect", []))
        # (audit owed-py: the call's warnings are kept: a "python_hidden" output is carried by the call's warning)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = by_name(path, call_function(fn, path, kwargs), wanted)
        # a process-state function (the entry's twice false: set_numeric_profile answers the default it replaces) is
        # called once; the second call was made for every function and changed the process for the later cases
        again = by_name(path, call_function(fn, path, kwargs), wanted) if entry.get("twice") else None
        json_outputs = slot_of(path).json_outputs
        for expect in case.get("expect", []):
            if slot_of(path).forms.get(expect["name"], {}).get("python_hidden"):
                # lane owed-py (the manifest's "python_hidden": solve's singular): Python's answer leaves this output
                # out (numpy's solve returns x). Audit owed-py: it is CHECKED through the call's warning, which carries
                # it (the core's RESULT notice, x_decomp/fn_entry.mojo `_singular_notice`): a nonzero diagonal number
                # i is the RuntimeWarning "Diagonal number i is exactly zero. Singular matrix.", 0 is no such warning
                # (was LEFT, so the expectation could never fail)
                if expect["name"] == "warning":
                    # (w5-python: a metric's "warning" word, d2_*_score's bit 1 "fewer than two samples", is the call's
                    # notice raised as Python's warning (UndefinedMetricWarning, a UserWarning): nonzero is a warning
                    # caught, 0 none. Was read as solve's RuntimeWarning text, so it could never pass)
                    texts = [str(w.message) for w in caught]
                    for i in expect.get("values") or [0]:
                        assert bool(int(i)) == bool(texts), (path, expect["name"], case.get("source"), int(i), texts)
                    continue
                texts = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
                for i in expect.get("values") or [0]:
                    said = "Diagonal number %d is exactly zero. Singular matrix." % int(i)
                    if int(i):
                        assert said in texts, (path, expect["name"], case.get("source"), "no warning", said, texts)
                    else:
                        assert not any("is exactly zero. Singular matrix." in t for t in texts), (
                            path, expect["name"], case.get("source"), "a regular matrix warned", texts)
                continue
            if isinstance(out, dict) and set(out) <= set(slot_of(path).out_names):
                got = expected_of(out, expect["name"], path)
            elif isinstance(out, dict) and expect["name"] in out:
                got = out[expect["name"]]  # one output that is a named list's dict: its item by name
            elif "." in expect["name"]:
                got = expected_of(out, expect["name"], path)  # (lane r8-go-py: a dotted name, section 5)
            else:
                got = out
            if "contains" in expect:
                # lane mrun2-py (function_smoke.c, lane cases2): a TEXT output holding this substring, its values' NULs
                # read as newlines; a JSON output the adapter decoded is searched as its text re-encoded
                text = json.dumps(got) if expect["name"] in json_outputs and not isinstance(got, str) else as_text(got)
                assert expect["contains"] in text.replace("\0", "\n"), (path, expect["name"], expect["contains"],
                                                                         text[:600])
                continue
            if expect["name"] in json_outputs and "values" not in expect:
                # a JSON output's expectation given as its text: the decoded value, or the text itself for a plain word
                try:
                    want = json.loads(expect["text"])
                except ValueError:
                    want = expect["text"]
                assert got == want, (path, expect["name"], got, want)
                continue
            if expect["name"] in json_outputs:
                # lane AUDIT-A3-PYTHON: a JSON output is returned as the value it encodes; the case gives its bytes
                want = json.loads(bytes(int(v) for v in expect["values"]).decode("utf-8"))
                assert got == want, (path, expect["name"], got, want)
                continue
            if expect.get("dtype") == "TEXT" or ("text" in expect and "values" not in expect):
                # ABI 11: a TEXT output's exact value (a classification report, a format name)
                assert as_text(got) == expect["text"].rstrip("\0"), (path, expect["name"], got)
                continue
            if expect.get("dtype") in _EXPECT_DTYPES:
                assert np.asarray(got).dtype == _EXPECT_DTYPES[expect["dtype"]], (path, expect["name"],
                                                                                  np.asarray(got).dtype)
            if expect.get("shape") is not None:
                assert tuple(np.shape(got)) == tuple(expect["shape"]), (path, expect["name"], np.shape(got))
            # (audit fix-py-conf: the message carries the case's source, what Python answered (its type and first
            # values) and what the case wants, so a mismatch is read from the log line: nine metrics cases failed here
            # with the path and the name only)
            assert same(got, expect["values"], expect.get("tolerance", 0)), (
                path, expect["name"], case.get("source"), type(got).__name__,
                repr(got)[:200], list(expect["values"])[:8])
        if entry.get("twice"):
            # the same answer twice, value for value (lane fix-py-conf: `same_twice`, every form the function answers:
            # a TEXT, a nested list, a result object, a state; was a float64 view of each output, which a text output
            # ("could not convert string to float: 'red'"), a ragged one or an object refused)
            # (audit fix-py-conf: the message names the case and the outputs that differ, with both answers' heads;
            # the old check's 13 "assert False" were mostly complex outputs it compared as their real part against the
            # second answer's (re, im) pairs: fft.*, signal.stft / csd)
            # (lane owed-py, the audit's 13th: function_smoke.c compares the second call on the outputs the case
            # EXPECTS, each by its bits; an output the case does not name may differ by design (an unseeded splitter's
            # draw: AGENTS.md "splitters vary"), so a dict answer is compared on the expected names it holds, as the C;
            # any other answer whole)
            named = [k for k in wanted if isinstance(out, dict) and k in out]
            if named and isinstance(again, dict):
                out_cmp = {k: out[k] for k in named}
                again_cmp = {k: again.get(k) for k in named}
            else:
                out_cmp, again_cmp = out, again
            assert same_twice(again_cmp, out_cmp), (
                path, "a second call answered differently", case.get("source"),
                [(k, repr(out_cmp[k])[:120], repr(again_cmp.get(k))[:120]) for k in out_cmp
                 if not same_twice(again_cmp.get(k), out_cmp[k])]
                if isinstance(out_cmp, dict) and isinstance(again_cmp, dict)
                else (repr(out_cmp)[:160], repr(again_cmp)[:160]))
    # (audit fix-py-conf: the unknown keyword rides on a SERVED case: a refusal case's own keywords are refused first,
    # logistic_inference's first case gives `penalty`, refused "unexpected keyword argument 'penalty'" before `bogus`)
    passable = [c for c in entry["cases"] if not case_left(c) and not c.get("refusal")]
    passable = [k for k in (function_kwargs(fn, held, c) for c in passable) if not isinstance(k, str)]
    if passable:
        kwargs = dict(passable[0], bogus=True)
        # (lane owed-py: Python's words name the def it runs, the target class's method for an alias's path)
        unknown = entry["unknown_keyword"]
        if held != entry["function"]:
            unknown = unknown.replace(entry["function"] + "(", held + "(", 1)
        kw_to = (_api()["functions"].get(held) or {}).get("python_kwargs_to")
        if kw_to:
            # (w5-python: Python's **kwds of such a def are its target class's keywords (Scanpy's rank_genes_groups
            # **kwds, LogisticRegression's), so an unknown one is refused by that class's constructor in Python's words)
            unknown = "TypeError: %s.__init__() got an unexpected keyword argument 'bogus'" % kw_to["class"]
        refuses(lambda: call_function(fn, held, kwargs), unknown)
    if left:
        pytest.skip("LEFT: " + "; ".join(left))


# ---- THE MEMBER CASES (M records; lane mrun-py, 2026-12-09). The form: docs/plans/CONFORMANCE_MEMBER_CASES.md; the
# reference interpreter: src/capi/tests/member_cases_run.h (its function named beside each piece below). One fixed
# interpreter, no per-case code: make the case's estimator by name through its PUBLIC Python class, call its methods
# and read its attributes as a Python user does, compare each answer by the record's expectation words. Python's forms:
#   make        the generated class called with the construct values as keywords (mc_make); a name with no Python
#               class is made by name through the core (`_construct_by_name`), so its refusal is the core's words
#   method      getattr(obj, name)(**keywords): every array under its key (X / y / sample_weight / a block array), every
#               value under its key (mc_method); the answer read by the method's output names (`_answer_fields`)
#   attribute   getattr(obj, name) (mc_attribute_field)
#   save        obj.save_bytes(); its "format" read from the bytes by the adapter's mojolearn_model_format binding (the
#               Python package has no public reader of a file's format: PRODUCT GAP in lane mrun-py's RESULT), its
#               "length" len(bytes)
#   load        mojolearn_capi.load_model(bytes) (mc_call "load")
#   clone       obj.__sklearn_clone__() (scikit-learn's clone protocol; mc_call "clone")
#   set_params  obj.set_params(**values)
#   digest      obj.fitted_digest() (mojolearn_member_digest)
# A refusal is the exception the call raises, read as the core's text (`core_text`: "<Class>: <message>"). A word this
# runner cannot run is SKIPPED with the case's name (never passed silently): a fit's stated `classes` count when y does
# not hold every code 0 .. count-1 (Python passes labels, the core encodes them: with every code present that is the
# same fit), a BF16 array without ml_dtypes, and a make by name of a class Python does not offer with construct values
# (lane final-adapt: a framework make runs, through `from_framework`). A call that USES a state or an output a skipped call
# would have made is skipped with it. A failing check names the lane, the case, the call index and its op, as mc_fail
# does.
#
# VERSION 2 (lane mrun2-py, 2026-12-09; the form: docs/plans/CONFORMANCE_MEMBER_CASES.md section 8; the C: lane cases2's
# member_cases_run.h). A record lists the version-2 words it uses ("words"); a word not in `_KNOWN_WORDS` FAILS the case
# naming it (mc_word_known). Python's forms of the version-2 words:
#   ref / refs  a state value is the Python estimator itself; an estimator list a list of them, (name, estimator)
#               pairs when the record names them, "drop" / "passthrough" as those strings (mc_construct, mc_ref_handles)
#   dict        a dict {key: number | text} (numeric keys as floats) (mc_value_dict)
#   array_value / vector    a float64 numpy array (cols 0 a vector) (mc_values_h MOJOLEARN_VALUE_ARRAY)
#   construct_lists         an int64 numpy array / a list of str (mc_construct)
#   from        an earlier output read as an int / float (its first element), an int64 array, or a list of tensor ids
#   bits / fill / reshape   an array from its stored words, generated by the rule (each operation its own rounding,
#               as mc_fill_bytes), an earlier output reshaped (mc_bits_bytes, mc_fill_bytes, mc_arrays)
#   function    the public function by its path, called with every array and value as keywords (mc_function); its
#               answer read by the function's output names
#   result      the handle-valued attribute read (getattr), its estimators and their "family"
#               (mojolearn_estimator_result)
#   states      a state output (a Python estimator, or a list of them) taken as a state of the case (mc_take_states)
#   training_digest  fitted_training_digest() (mojolearn_member_training_digest)
#   get_param   the core's answer for the key through the adapter's binding of mojolearn_estimator_get_param: kind,
#               number, integer, handle and text, the C fields (Python's public get_params answers Python values, and
#               the case's kind words are the C interface's value codes)
#   ctor        "Class.maker" is the generated class's named constructor (SCVI.load)
#   expectations    at / row / col / apply on each side, the relations and checks of section 8.4 (mc_view_of,
#               mc_other_side, mc_expect); or_served, contains_all; hex files
# An output's `positions` mark shifts by the state's index base: 0 in Python, so values / in_set / not_in / partition
# compare as given.

#: {case_dir} (mc_case_dir): $MOJOLEARN_CASE_DIR, else build/capi under the repository root (pytest may run anywhere)
CASE_DIR = os.environ.get("MOJOLEARN_CASE_DIR") or str(REPO / "build" / "capi")
_MEMBER_COLUMNS = ("any", "cpu", "gpu", "identical", "fast", "gpu_identical", "gpu_fast", "gpu_fast_cuda_hip")
#: the numpy dtype of an output -> its dtype word (conformance_cases.py DTYPES; mc_dtype_code)
_DTYPE_WORDS = {"float32": "F32", "float64": "F64", "int32": "I32", "int64": "I64", "uint8": "U8", "uint32": "U32",
                "int8": "I8", "bool": "BOOL", "complex64": "C64", "complex128": "C128", "bfloat16": "BF16",
                "datetime64[ns]": "DATETIME_NS", "float16": "F16"}
_ARRAY_DTYPES = dict(_NP_DTYPES, BOOL=np.bool_)
#: the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS: every one; mc_word_known)
_KNOWN_WORDS = frozenset((
    "ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill", "reshape",
    "function", "result", "states", "training_digest", "get_param", "framework", "ctor", "make_only", "at", "row",
    "col", "apply", "nan", "absent", "count", "partition", "distinct", "not_in", "less_than", "at_most",
    "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift", "ref_plus",
    "ref_minus", "case_dir_expect", "or_served", "contains_all", "hex",
    # lane adopt-py: the words of src/capi/tests/member_cases_core_forms.json (`_core_form_call`; named_fit: the fit's
    # result object, `_answer_fields`)
    "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm", "named_fit"))
#: audit core-forms (2026-12-10): the core-forms words still SKIPPED with the reason (lane adopt-py taught all eight)
_CORE_FORMS_PENDING = frozenset()
#: lane adopt-py: the ops `_core_form_call` makes
_CORE_FORM_OPS = frozenset(("present", "get_params", "closed", "items_refuse", "state_save", "state_load",
                            "attribute_cm"))
#: the bytes of one stored element (a complex dtype: one part, its words are its parts) (conformance_cases.py
#: DTYPE_BYTES; mc_element_bytes); ESTIMATOR: a state handle, int64
_DTYPE_BYTES = {"F32": 4, "F64": 8, "I32": 4, "I64": 8, "U8": 1, "BF16": 2, "U32": 4, "I8": 1, "C64": 4, "C128": 8,
                "BOOL": 1, "ESTIMATOR": 8, "DATETIME_NS": 8, "F16": 2}
#: MINSTD's modulus and multiplier (the `lcg` fill rule)
_LCG_M, _LCG_A = 2147483647, 48271


class _Broken(Exception):
    """A call the RUNNER could not make (a record it cannot read): failed, never read as the library's refusal
    (MC_BROKEN)."""


class _Skipped(Exception):
    """A word this runner cannot run: the call is SKIPPED with its reason (the case reports it by name)."""


class _Held:
    """A make held until the fit that gives a construct_input class its data (w2-python, `_MemberCase.make`): the
    C's make then fit is Python's one constructor call with that data (`remake`). It answers nothing else."""

    def __init__(self, name):
        self._NAME = name


def _member_column_matches(word):
    """mc_column_matches: True / False on this library's column; an unknown word fails the case."""
    gpu, fast = COLUMN["device"] == "gpu", COLUMN["numeric_mode"] == "fast"
    table = {"any": True, "cpu": not gpu, "gpu": gpu, "identical": not fast, "fast": fast,
             "gpu_identical": gpu and not fast, "gpu_fast": gpu and fast,
             "gpu_fast_cuda_hip": gpu and fast and COLUMN["vendor"] in ("cuda", "hip")}
    word = word or "any"
    if word not in table:
        raise _Broken("a column word %r this runner does not know" % word)
    return table[word]


def _case_text(text):
    """mc_text: every "{case_dir}" replaced; a repository path ("src/...", "build/...") under the repository root, as
    the function cases read it (`repository_text`): the C runner runs at the root, pytest in python_capi (w2-python:
    "BpeTokenizer rank file does not exist: .../python_capi/src/checks/oracle_fixtures/tokenizer_lm1/ranks.tsv")."""
    return repository_text(text.replace("{case_dir}", CASE_DIR)) if isinstance(text, str) else text


def _number(x):
    """A record number: a JSON number, or the words "inf" / "-inf" / "nan" (conformance_cases.py `_number`)."""
    return float(x)


class _Field:
    """One output read as data (mc_field): its dtype word, its shape, its elements as float64 (a complex output's
    (re, im) parts interleaved), its TEXT values (a str output, a list of str, a decoded JSON value re-encoded), and the
    Python object itself (an input of a later call, as the user passes it on)."""

    __slots__ = ("obj", "dtype", "shape", "values", "texts", "json", "raw", "states")

    def __init__(self, obj):
        self.obj, self.json, self.texts, self.values, self.shape, self.dtype = obj, None, None, [], (), "NONE"
        # version 2: `raw` the stored elements (a complex output's parts) for `bits` and exact int64 words (mc_word);
        # `states` the estimators of a state output (a handle-valued attribute, a function's new state), for `states`
        self.raw, self.states = None, None
        if obj is None:
            return
        if isinstance(obj, rt._Estimator) or (isinstance(obj, (list, tuple)) and obj
                                              and all(isinstance(e, rt._Estimator) for e in obj)):
            # a state output (mojolearn_estimator_result's ESTIMATOR field): its handles, as the C reads them
            self.states = [obj] if isinstance(obj, rt._Estimator) else list(obj)
            self.raw = np.asarray([e.__dict__.get("_handle", 0) for e in self.states], dtype=np.int64)
            self.dtype, self.shape, self.values = "ESTIMATOR", (len(self.states),), self.raw.astype(np.float64).tolist()
            return
        if isinstance(obj, (bytes, bytearray)):
            obj = obj.decode("utf-8")
        if isinstance(obj, str):
            self.dtype, self.texts, self.shape = "TEXT", [obj], (1,)
            return
        a = None
        if not isinstance(obj, dict):
            try:
                a = np.asarray(obj)
            except ValueError:  # a ragged nesting: a decoded JSON value
                a = None
        if a is None or (a.dtype.kind == "O" and any(isinstance(v, (dict, list, tuple)) for v in a.ravel().tolist())):
            # a TEXT output of form json, decoded by the adapter: its text re-encoded with Python's default separators
            # (", " and ": "), so a `contains` phrase written as "key": value matches; an exact `text` compares the
            # decoded values (`_expect_text`)
            text = json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
            self.dtype, self.json, self.texts, self.shape = "TEXT", obj, [text], (1,)
            if isinstance(obj, (list, tuple)):
                # lane fix-py-conf: a ragged nesting of numbers (the core's nested list answer, rows of different
                # lengths) also reads as its elements in order, as the C reads the RESULT's elements
                try:
                    flat = _flat_answer(obj)
                    if flat.dtype.kind in "biuf":
                        self.values = flat.astype(np.float64).tolist()
                        self.shape = (len(self.values),)
                except (TypeError, ValueError):
                    pass
            return
        self.shape = tuple(a.shape)
        if a.dtype.kind in "USO":
            self.dtype, self.texts = "TEXT", [str(v) for v in a.ravel().tolist()]
            return
        self.dtype = _DTYPE_WORDS.get(a.dtype.name, a.dtype.name)
        self.raw = np.ascontiguousarray(a).ravel()
        if np.iscomplexobj(a):
            self.raw = self.raw.view(np.float32 if a.dtype == np.complex64 else np.float64)  # its (re, im) parts
            a = np.stack([a.real, a.imag], axis=-1)
        self.values = np.ravel(a.astype(np.float64)).tolist()

    @property
    def joined(self):
        """mc_joined_text: every TEXT value, NULs read as newlines (contains / not_contains search them all). Each value
        ends with its newline, as each C value ends with its NUL (w2-python: "the text lacks 'x0\\nx1\\nx2\\n'" of
        get_feature_names_out and the classes' texts, the last value had no newline)."""
        return None if self.texts is None else "".join(t + "\n" for t in self.texts).replace("\0", "\n")

    def word(self, i):
        """mc_word: element i as an exact int64 (a handle, a tensor id, a count: never through a double when it is
        stored as an integer)."""
        if self.raw is not None and self.raw.dtype.kind in "iu" and 0 <= i < self.raw.size:
            return int(self.raw[i])
        return int(self.values[i]) if 0 <= i < len(self.values) else 0

    def units(self, size):
        """The stored elements as unsigned words of `size` bytes in the host's order (the `bits` check), or None."""
        if self.raw is None or self.raw.dtype.itemsize != size:
            return None
        return self.raw.view(np.dtype("u%d" % size))


def _close(got, want, tol, rtol, absolute):
    """mc_close: NaN matches NaN; tolerance and rtol both 0: the same float64 bits; inf exactly; else
    |got - want| <= tol + rtol * |want| (`absolute`: on |got| and |want|, an eigenvector's sign)."""
    if absolute:
        got, want = abs(got), abs(want)
    if math.isnan(want):
        return math.isnan(got)
    if tol == 0.0 and rtol == 0.0:
        return struct.pack("<d", got) == struct.pack("<d", want)
    if math.isinf(want):
        return got == want
    return abs(got - want) <= tol + rtol * abs(want)


class _MemberCase:
    """One M record replayed (mc_case): its named results ($k -> a state, the outputs of a call, a save's bytes), the
    failures and the skipped words, each naming the case, the call and its op."""

    def __init__(self, record):
        self.r = record
        self.label = "%s.%s" % (record.get("lane") or "?", record.get("name") or "?")
        self.states, self.outputs, self.blobs = {}, {}, {}
        self.failures, self.skipped = [], []
        self.call, self.op = -1, "make"
        #: the "$k" names a SKIPPED call would have made: a later call using one is skipped with it (never failed)
        self.skipped_names = set()
        #: {id(state): (class name, construct)} of the states this case made (`remake`)
        self.made = {}

    def state(self, name):
        """The state "$k" of the case (mc_slot_named of an MC_STATE); a name a skipped call would have made skips."""
        if name in self.skipped_names:
            raise _Skipped("it uses %s, which a skipped call makes" % name)
        found = self.states.get(name)
        if found is None:
            raise _Broken("%s: no such state (refused, or never made)" % name)
        return found

    def where(self):
        return ("member case %s (the make)" % self.label if self.call < 0 else
                "member case %s call %d (%s)" % (self.label, self.call, self.op))

    def fail(self, words):
        self.failures.append("%s: %s" % (self.where(), words))

    def skip(self, words):
        self.skipped.append("%s: SKIPPED %s" % (self.where(), words))

    # ---- inputs

    def refs(self, refs, names):
        """mc_ref_handles (version 2 `refs`): an estimator list as Python's list of estimators, (name, estimator)
        pairs when the record names them, "drop" / "passthrough" as those words (MOJOLEARN_HANDLE_DROP /
        _PASSTHROUGH)."""
        items = [r if r in ("drop", "passthrough") else self.state(r) for r in refs]
        return list(zip(names, items)) if names else items

    @staticmethod
    def dict_value(e):
        """mc_value_dict (version 2 `dict`): {key: value} (numeric_keys: the keys as numbers); a text value where
        dict_texts holds one, else its number ("nan" words read). Python's dict goes as the core's TREE form (a
        flat dict of numbers decoded by the core as its DICT value)."""
        numeric = bool(e.get("numeric_keys"))
        out = {}
        for k, num, text in zip(e["dict_keys"], e["dict_numbers"], e["dict_texts"]):
            out[float(k) if numeric else k] = text if text else _number(num)
        return out

    def construct_values(self, items):
        """cr_construct_values / mc_construct: the E records' {param, kind, value, cols} as the constructor's keywords;
        version 2: a state (ref), an estimator list (refs), a dict, a vector (cols 0), integers, texts."""
        out = {}
        for c in items:
            kind = c["kind"]
            if kind == "estimator":
                v = self.state(c["ref"])
            elif kind == "estimators":
                v = self.refs(c["refs"], c.get("names"))
            elif kind == "dict":
                v = self.dict_value(c)
            elif kind == "array" and not c.get("cols"):
                v = np.asarray([_number(x) for x in c["value"]], dtype=np.float64)  # version 2 `vector`
            elif kind == "array":
                # (w2-python, the flat-with-cols rule of the Go and C++ runners: rows of `cols`, so an empty value is
                # (0, cols), csmoke_c.p3xnb_svgp_inducing_empty; was 1-D (0,))
                flat = [_number(x) for row in c["value"] for x in (row if isinstance(row, list) else [row])]
                v = np.asarray(flat, dtype=np.float64).reshape(-1, int(c["cols"]))
            elif kind == "str":
                v = _case_text(c["value"])
            elif kind == "texts":
                v = [_case_text(t) for t in c["value"]]  # (version 2 `construct_lists`; mc_text on each)
            else:
                try:
                    v = _stated(kind, c.get("value"))
                except (ValueError, KeyError) as why:
                    raise _Broken("construct value %s: %s" % (c["param"], why))
            out[c["param"]] = v
        return out

    def values(self, items):
        """mc_values / mc_values_h: a call's values as Python keywords (kind int / float / bool / str / None / numbers /
        integers / texts; "estimator": the state named by its ref, the Python estimator itself; version 2: an
        estimator list (refs), a dict, an array (array_value), a value read from an earlier output (from))."""
        out = {}
        for v in items:
            kind = v["kind"]
            if v.get("from"):
                out[v["key"]] = self.value_from(v)
            elif kind == "estimator":
                out[v["key"]] = self.state(v.get("ref"))
            elif kind == "estimators":
                out[v["key"]] = self.refs(v["refs"], v.get("names"))
            elif kind == "dict":
                out[v["key"]] = self.dict_value(v)
            elif kind == "array":
                # version 2 `array_value` (MOJOLEARN_VALUE_ARRAY: the elements row-major, cols 0 a vector)
                arr = np.asarray([_number(x) for x in v["tuple"]], dtype=np.float64)
                cols = int(v.get("cols") or v.get("number") or 0)
                out[v["key"]] = arr.reshape(-1, cols) if cols else arr
            elif kind == "int":
                out[v["key"]] = int(v["integer"])
            elif kind == "float":
                out[v["key"]] = float(v["number"])
            elif kind == "bool":
                out[v["key"]] = bool(v["integer"] or v["number"])
            elif kind == "str":
                out[v["key"]] = _case_text(v["text"])
            elif kind == "None":
                out[v["key"]] = None
            elif kind == "numbers":
                out[v["key"]] = tuple(_number(x) for x in v["tuple"])
            elif kind == "integers":
                out[v["key"]] = np.asarray(v["integers"], dtype=np.int64)
            elif kind == "texts":
                out[v["key"]] = [_case_text(t) for t in v["texts"]]
            else:
                raise _Broken("a value of kind %r this runner does not know" % kind)
        return out

    def array(self, a):
        """mc_arrays: one input array as the user passes it: numpy of its dtype in its shape (rank-1 X as n x 1, as
        the C passes it; rank 3 as given); TEXT a numpy str array; C64 / C128 from (re, im) parts; BF16 from its bits;
        a ref "$k.field" the earlier output itself (version 2 `reshape`: under the record's shape, the same count);
        version 2 `bits` / `fill`: the elements from their stored words / generated by the rule."""
        if a.get("ref"):
            obj = self.read_ref(a["ref"]).obj
            if a.get("shape"):
                arr = np.asarray(obj)
                want = 1
                for e in a["shape"]:
                    want *= int(e)
                if arr.size != want:
                    raise _Broken("array %s: %s holds %d elements, the reshape asks %d" % (a["key"], a["ref"], arr.size,
                                                                                         want))
                obj = arr.reshape(tuple(int(e) for e in a["shape"]))
            return obj
        dtype, shape, data = a["dtype"], tuple(a["shape"]), a["data"]
        if "bits" in a or "fill" in a:
            arr = self.bits_array(a) if "bits" in a else self.fill_array(a)
            arr = arr.reshape(shape)
            if a.get("to") == "x" and arr.ndim == 1:
                arr = arr.reshape(-1, 1)  # mc_method: X of rank 1 is n x 1
            return arr
        if dtype == "TEXT":
            # (w17-python, conv_c.py28 call 3: an EMPTY TEXT array is a str array of no items, as the C passes TEXT; was
            # np.asarray([]), float64, so read_smiles([]) met the numeric X's rank refusal, not 'no molecules')
            return np.asarray([_case_text(s) for s in data]) if data else np.asarray([], dtype=str)
        if dtype in _COMPLEX:
            part, whole = _COMPLEX[dtype]
            arr = np.asarray([_number(x) for x in data], dtype=part).view(whole)
        elif dtype == "BF16":
            if _ml_dtypes is None:
                raise _Skipped("array %s is BF16 and ml_dtypes (numpy's bfloat16) is not installed" % a["key"])
            arr = np.asarray(data, dtype=np.uint16).view(_ml_dtypes.bfloat16)
        elif dtype in _ARRAY_DTYPES:
            np_dtype = _ARRAY_DTYPES[dtype]
            arr = np.asarray([x if isinstance(x, int) else _number(x) for x in data], dtype=np_dtype)
        else:
            raise _Broken("array %s: a dtype %r this runner does not know" % (a["key"], dtype))
        arr = arr.reshape(shape)
        if a.get("to") == "x" and arr.ndim == 1:
            arr = arr.reshape(-1, 1)  # mc_method: X of rank 1 is n x 1
        return arr

    @staticmethod
    def _typed(units, dtype, key):
        """Unsigned words (the stored bytes in the host's order) viewed as the array's dtype (a complex dtype: its
        (re, im) parts; BF16: ml_dtypes' bfloat16, SKIPPED without it)."""
        if dtype in _COMPLEX:
            return units.view(_COMPLEX[dtype][1])
        if dtype == "BF16":
            if _ml_dtypes is None:
                raise _Skipped("array %s is BF16 and ml_dtypes (numpy's bfloat16) is not installed" % key)
            return units.view(_ml_dtypes.bfloat16)
        if dtype not in _ARRAY_DTYPES:
            raise _Broken("array %s: a dtype %r this runner does not know" % (key, dtype))
        return units.view(_ARRAY_DTYPES[dtype])

    def bits_array(self, a):
        """mc_bits_bytes (version 2 `bits`): each hex word (2 x the element's bytes, most significant digit first;
        a complex element: one word a part) as the element's bytes in the host's order."""
        size = _DTYPE_BYTES.get(a["dtype"])
        words = a["bits"]
        if not size or any(len(w) != 2 * size for w in words):
            raise _Broken("array %s: its bits could not be read" % a["key"])
        units = np.asarray([int(w, 16) for w in words], dtype=np.uint64).astype(np.dtype("u%d" % size))
        return self._typed(units, a["dtype"], a["key"])

    def fill_array(self, a):
        """mc_fill_bytes (version 2 `fill`, the form's section 8.2): n elements generated in float64, each operation
        its own statement (rounded on its own: Python floats are IEEE doubles and fuse nothing), then stored as
        mc_store stores them: a float dtype rounded from the double; an integer dtype the double truncated to int64
        (the lcg of an integer dtype its own integer), then cut to the dtype's width (C's casts); BF16 those bits."""
        fill, dtype = a["fill"], a["dtype"]
        n = 1
        for e in a["shape"]:
            n *= int(e)
        rule = fill.get("rule")
        real = dtype in ("F32", "F64")
        start, step, stop = _number(fill["start"]), _number(fill["step"]), _number(fill["stop"])
        lo, hi = _number(fill["lo"]), _number(fill["hi"])
        values = [_number(x) for x in fill.get("values") or ()]
        times, x = int(fill.get("times") or 0), int(fill.get("seed") or 0)
        d = 0.0
        if rule == "linspace" and n > 1:
            span = stop - start
            d = span / float(n - 1)
        doubles, words = [], []
        for i in range(n):  # driver-loop: over one array's generated elements (the rule is a recurrence)
            w = None
            if rule == "arange":
                p = float(i) * step
                v = start + p
            elif rule == "linspace":
                p = float(i) * d
                v = stop if (i == n - 1 and n > 1) else start + p
            elif rule == "lcg":
                x = (_LCG_A * x) % _LCG_M
                if real:
                    u = float(x) / float(_LCG_M)
                    span = hi - lo
                    p = span * u
                    v = lo + p
                else:
                    ilo, ihi = int(lo), int(hi)
                    w = ilo + x % (ihi - ilo + 1)
                    v = float(w)
            elif rule == "tile" and values:
                v = values[i % len(values)]
            elif rule == "repeat" and values and times > 0:
                v = values[(i // times) % len(values)]
            else:
                raise _Broken("array %s: its fill could not be read (rule %r)" % (a["key"], rule))
            doubles.append(v)
            if not real:
                # C's (int64_t)v: truncation toward zero. (w5-python: an integer dtype's only: a float fill's "nan" /
                # "inf" has no int, "cannot convert float NaN to integer" refused every float case holding one)
                words.append(w if w is not None else int(v))
        if real:
            return np.asarray(doubles, dtype=np.float64).astype(_ARRAY_DTYPES[dtype])
        ints = np.asarray(words, dtype=np.int64)
        if dtype == "I64":
            return ints
        if dtype in ("I32", "U32", "I8"):
            return ints.astype(_ARRAY_DTYPES[dtype])  # (C's casts: the low bits)
        if dtype == "BF16":
            return self._typed(ints.astype(np.uint16), dtype, a["key"])
        if dtype in ("U8", "BOOL"):
            return self._typed(ints.astype(np.uint8), dtype, a["key"])  # (unsigned char)w; BOOL that byte
        raise _Broken("array %s: a fill of dtype %s" % (a["key"], dtype))

    def value_from(self, v):
        """mc_values_h's `from` (version 2): a value read from an earlier output: int / float its first element (int
        exactly when stored as an integer); integers its elements as an exact int64 array; tensors the ids as a list
        (Python's TENSORS form, a parameter read as tensor ids)."""
        f = self.read_ref(v["from"])
        kind = v["kind"]
        count = len(f.values)
        if kind in ("int", "float") and count < 1:
            raise _Broken("value %s: %s holds no element" % (v["key"], v["from"]))
        if kind == "int":
            return f.word(0)
        if kind == "float":
            return float(f.values[0])
        ids = [f.word(i) for i in range(count)]
        return np.asarray(ids, dtype=np.int64) if kind == "integers" else ids

    # ---- outputs

    def read(self, fields, name):
        """mc_read: output `name` of a call's fields ("" its one output; "value" the field so named, else the call's
        scalar)."""
        if not name:
            data = {k: v for k, v in fields.items() if k not in getattr(fields, "tensors", ())}
            if len(data) != 1:
                raise _Broken("the call answers %d outputs (%s): the expectation names one (of)"
                              % (len(data), ", ".join(sorted(data)) or "none"))
            return _Field(next(iter(data.values())))
        if name in fields:
            return _Field(fields[name])
        walked = _walk_dotted(fields, name) if getattr(fields, "path", None) is None else _NOT_FOUND
        if walked is not _NOT_FOUND:
            return _Field(walked)
        if list(fields) == [""] and name != "value":
            # a method whose slot names no output (its Python answer is the one value): the one output by any name
            return _Field(fields[""])
        if name == "value":
            # mc_read's "else the call's scalar" (member_cases_run.h:426: the C call's *value, a method's one SCALAR
            # output): the one scalar among the call's outputs (lane w14-core: Sequential.loss_and_grads answers loss and
            # grads, so "value" is its loss, as in C; was found only when the call answered one output)
            scalars = [v for v in fields.values() if np.ndim(v) == 0 and not isinstance(v, (str, bytes, dict))]
            if len(scalars) == 1:
                return _Field(scalars[0])
        path = getattr(fields, "path", None)
        if path is not None:
            # version 2 `function`: an item of a list / per-item output by its field name ("<output>_<i>", a named
            # item), as the function cases read them (`expected_of`)
            try:
                return _Field(expected_of(dict(fields), name, path))
            except (AssertionError, AttributeError):
                pass
        raise _Broken("no output %s (the call answers %s)" % (name, ", ".join(sorted(fields)) or "nothing"))

    def read_quiet(self, fields, name):
        """mc_read_quiet (version 2 `absent`): the output, or None when the call answers none of that name (Python's
        None is its form of an output not answered)."""
        try:
            f = self.read(fields, name)
        except _Broken:
            return None
        return None if f.obj is None else f

    def read_ref(self, ref):
        """mc_read_ref: "$k" or "$k.field" of an earlier call (a name a skipped call would have made skips)."""
        head, _dot, field = ref.partition(".")
        if head in self.skipped_names:
            raise _Skipped("it uses %s, which a skipped call makes" % ref)
        if head not in self.outputs:
            raise _Broken("%s: no earlier result %s (refused, or never made)" % (ref, head))
        return self.read(self.outputs[head], field)

    # ---- the refusal and the expectations

    def refusal_here(self, refusals):
        """mc_refusal_here: the first refusal whose column matches this library's, or None."""
        for r in refusals or ():
            if _member_column_matches(r.get("column")):
                return r
        return None

    def check_refusal(self, error, r):
        """mc_check_refusal: the call raised and its text matches (text exact / prefix / contains / not_contains /
        any); version 2 `contains_all`: the refusal's other phrases ("also") are in the words too."""
        match, want = r.get("match"), r.get("text") or ""
        if error is None:
            self.fail('was not refused (expected %s "%s")' % (match, want))
            return
        got = rt.core_text(error)
        good = {"text": lambda: got == want, "prefix": lambda: got.startswith(want),
                "contains": lambda: want in got, "not_contains": lambda: bool(got) and want not in got,
                "any": lambda: bool(got)}.get(match, lambda: False)()
        good = good and all(phrase in got for phrase in r.get("also") or ())
        if not good:
            self.fail("refused with\n  got:  %s\n  want (%s): %s" % (got, match, want))

    def expect(self, fields, x):
        """mc_expect: one expectation of the call's output, on its column only. dtype / shape / absent / bits' element
        size read the output as stored; every other check reads its view (version 2: at / row / col, then apply)."""
        if not _member_column_matches(x.get("column")):
            return
        of = x.get("of") or ""
        what = of or "its output"
        tol, rtol, absolute = float(x.get("tolerance") or 0.0), float(x.get("rtol") or 0.0), bool(x.get("abs"))
        if x.get("absent"):
            # version 2 `absent`: the call answers no output of that name
            if self.read_quiet(fields, of) is not None:
                self.fail("%s: answered, expected absent" % what)
            return
        try:
            f = self.read(fields, of)
        except _Broken as why:
            self.fail(str(why))
            return
        if "dtype" in x and f.dtype != x["dtype"]:
            self.fail("%s: dtype %s, expected %s" % (what, f.dtype, x["dtype"]))
        if "shape" in x:
            want_shape = list(x["shape"])
            # (version 2 `shape_any`: an expected extent -1 matches any)
            if len(f.shape) != len(want_shape) or any(w >= 0 and g != w for g, w in zip(f.shape, want_shape)):
                self.fail("%s: shape %s differs from the expected shape %s" % (what, tuple(f.shape),
                                                                              tuple(want_shape)))
        if f.texts is not None and not f.values and ("at" in x or "count" in x):
            # lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's
            # values are its texts, never a numeric view, which a TEXT field does not have: `count` counts them, `at`
            # selects them for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
            if "count" in x and len(f.texts) != int(x["count"]):
                self.fail("%s: %d elements, expected %d" % (what, len(f.texts), int(x["count"])))
            if "at" in x:
                for k in x["at"]:
                    k = int(k)
                    if not 0 <= k < len(f.texts):
                        self.fail("%s: value %d is outside its text" % (what, k))
                    elif "text" in x and f.texts[k] != _case_text(x["text"]):
                        self.fail("%s[%d]: text\n  got:  %s\n  want: %s" % (what, k, f.texts[k],
                                                                           _case_text(x["text"])))
                return
        if "text" in x and not _expect_text(f, _case_text(x["text"])):
            self.fail("%s: text\n  got:  %s\n  want: %s" % (what, f.texts[0] if f.texts else "(no text)",
                                                            _case_text(x["text"])))
        for key, negated in (("contains", False), ("not_contains", True)):
            for phrase in x.get(key) or ():
                phrase = _case_text(phrase)  # (version 2 `case_dir_expect`)
                text = f.joined
                has = text is not None and phrase in text
                if not has and text is not None and f.json is not None:
                    # (w10-python, round2b.onnx_read_value_dtypes: a JSON output the adapter decoded holds no layout of
                    # the core's indented text, '"a",\n    "f32"'; the phrase is matched outside the whitespace of either)
                    has = "".join(phrase.split()) in "".join(text.split())
                if has == negated:
                    self.fail('%s: the text %s "%s": %.600s' % (what, "holds" if negated else "lacks", phrase,
                                                                text if text is not None else "(no text)"))
        view = self.view(f, x, "", what)
        if view is None:
            return
        v, idx = view[0], view[1]
        n = len(v)
        if "values" in x:
            want = [_number(w) for w in x["values"]]
            if n != len(want):
                self.fail("%s: %d elements, expected %d" % (what, n, len(want)))
            for i, (g, w) in enumerate(zip(v, want)):
                if not _close(g, w, tol, rtol, absolute):
                    self.fail("%s[%d] = %.17g, expected %.17g (tolerance %g, rtol %g%s)"
                              % (what, i, g, w, tol, rtol, ", sign-free" if absolute else ""))
        if "bits" in x:
            # version 2 `bits`: the selected elements' stored bytes (a complex output: its parts), word by word
            size = _DTYPE_BYTES.get(f.dtype, 0)
            units = f.units(size) if size else None
            words = x["bits"]
            if n != len(words):
                self.fail("%s: %d elements, expected %d words" % (what, n, len(words)))
            for i, word in enumerate(words[:n]):
                k = idx[i] if idx is not None else i
                if units is None or len(word) != 2 * size or not 0 <= k < units.size or int(units[k]) != int(word, 16):
                    self.fail("%s[%d]: stored word differs from %s" % (what, i, word))
        for key, differ in (("same_as", False), ("differs_from", True)):
            if key not in x:
                continue
            if f.texts is not None and "ref_apply" not in x and "at" not in x:
                # a TEXT output against another: value for value
                try:
                    g = self.read_ref(x[key])
                except _Broken as why:
                    self.fail(str(why))
                    continue
                same = g.texts is not None and f.texts == g.texts
                if same == differ:
                    self.fail("%s %s %s" % (what, "is the same as" if differ else "differs from", x[key]))
                continue
            o = self.other_side(x, x[key], what)
            if o is None:
                continue
            # (one element broadcast; an empty side against a non-empty one is no match, never an index past the
            # end: lane fix-py-conf, it raised IndexError out of the runner)
            same = len(o) == n or ((len(o) == 1 or n == 1) and n > 0 and len(o) > 0)
            for i in range(max(n, len(o)) if same else 0):
                if not _close(v[0 if n == 1 else i], o[0 if len(o) == 1 else i], 0.0 if differ else tol,
                              0.0 if differ else rtol, absolute):
                    same = False
                    break
            if same == differ:
                # (audit fix-py-conf: the two sides' element counts in the words, so an empty side shows itself)
                self.fail("%s %s %s (%d elements against %d)" % (what, "is the same as" if differ else "differs from",
                                                                x[key], n, len(o)))
        for which, key in enumerate(("less_than", "at_most", "ratio_to")):
            # version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
            if key not in x:
                continue
            o = self.other_side(x, x[key], what)
            if o is None:
                continue
            if (len(o) != n and len(o) != 1 and n != 1) or (n == 0) != (len(o) == 0):
                self.fail("%s: %d elements against %s's %d" % (what, n, x[key], len(o)))
                continue
            ratio = _number(x.get("ratio", 0.0))
            for i in range(max(n, len(o))):
                a, b = v[0 if n == 1 else i], o[0 if len(o) == 1 else i]
                if which == 0:
                    good = a < b
                elif which == 1:
                    good = a <= b + tol
                else:
                    with np.errstate(all="ignore"):
                        q = float(np.float64(a) / np.float64(b))  # (C's double division: inf / NaN, no raise)
                    good = abs(q - ratio) <= tol + rtol * abs(ratio)
                if not good:
                    self.fail("%s[%d] = %.17g is not %s %s (%.17g%s)" % (what, i, a, key, x[key], b,
                                                                        ", ratio" if which == 2 else ""))
                    break
        if x.get("finite"):
            for i, e in enumerate(v):
                if not math.isfinite(e):
                    self.fail("%s[%d] = %g is not finite" % (what, i, e))
                    break
        if x.get("nan"):
            # version 2 `nan`: every selected element is NaN
            for i, e in enumerate(v):
                if not math.isnan(e):
                    self.fail("%s[%d] = %.17g is not NaN" % (what, i, e))
                    break
        if (f.texts is None or f.values) and "count" in x and n != int(x["count"]):
            self.fail("%s: %d elements, expected %d" % (what, n, int(x["count"])))
        if x.get("distinct"):
            seen = {}
            for i, e in enumerate(v):  # (C's ==: a NaN is never equal, -0.0 equals 0.0)
                if e in seen and e == e:
                    self.fail("%s[%d] = %s[%d] = %.17g: not distinct" % (what, seen[e], what, i, e))
                    break
                seen.setdefault(e, i)
        if "partition" in x:
            # version 2 `partition`: the same grouping as the labels (equal here iff equal there)
            labels = [_number(e) for e in x["partition"]]
            if n != len(labels):
                self.fail("%s: %d elements, the partition %d" % (what, n, len(labels)))
            else:
                self.check_partition(v, labels, what)
        if "range" in x:
            lo, hi = _number(x["range"][0]), _number(x["range"][1])
            for i, e in enumerate(v):
                if not (lo <= e <= hi):
                    self.fail("%s[%d] = %.17g is outside [%g, %g]" % (what, i, e, lo, hi))
                    break
        if "rows_sum" in x:
            want = _number(x["rows_sum"])
            rows = f.shape[0] if (len(f.shape) == 2 and n == len(f.values)) else 1
            cols = n // rows if rows > 0 and n else 0
            for i in range(rows):
                total = 0.0
                for j in range(cols):  # (the C's left-to-right sum)
                    total += v[i * cols + j]
                if not abs(total - want) <= tol + rtol * abs(want):
                    self.fail("%s row %d sums to %.17g, expected %g (tolerance %g, rtol %g)"
                              % (what, i, total, want, tol, rtol))
        if "monotone" in x:
            up = x["monotone"] == "up"
            for i in range(1, n):
                if (v[i] < v[i - 1]) if up else (v[i] > v[i - 1]):
                    self.fail("%s is not monotone %s at %d" % (what, x["monotone"], i))
                    break
        for key, negate in (("in_set", False), ("not_in", True)):
            # in_set: every element is one of these; not_in (version 2): none is
            if key not in x:
                continue
            choices = [_number(e) for e in x[key]]
            for i, e in enumerate(v):
                found = any(_close(e, w, tol, rtol, absolute) for w in choices)
                if found == negate:
                    self.fail("%s[%d] = %.17g is %s the expected values" % (what, i, e,
                                                                           "one of" if negate else "in none of"))
                    break

    def check_partition(self, v, labels, what):
        """mc_expect `partition`: elements a and b equal here iff their labels are equal (labels up to renaming). One
        pass: the first element of each value and of each label is the class's witness (C's pairwise rule, linear)."""
        here, there = {}, {}
        for i, (e, lab) in enumerate(zip(v, labels)):
            # (C's ==: a NaN equals nothing, so it is its own group on its side; -0.0 equals 0.0)
            a = i if e != e else here.setdefault(e, i)
            b = i if lab != lab else there.setdefault(lab, i)
            if a != b:
                j = min(a, b)
                self.fail("%s: elements %d and %d are %s, the partition has them %s"
                          % (what, j, i, "together" if a == j else "apart", "together" if b == j else "apart"))
                return

    def view(self, f, x, prefix, what):
        """mc_view_of (version 2): the elements of field f under the expectation's `<prefix>at / row / col`, then
        `<prefix>apply` (prefix "" its own output, "ref_" the other side of a relation), as (values, the flat index of
        each selected element or None after an apply, rows, cols); rows x cols a rank-2 output's extents, else rows
        the first axis and cols the rest (rank 0 / 1: cols 1). None (failed) when an index is outside the output."""
        v = list(f.values)
        n = len(v)
        rows = f.shape[0] if len(f.shape) >= 1 and f.shape[0] > 0 else n
        cols = max(n // rows if rows > 0 else 1, 1)
        idx = list(range(n))
        at, row, col = x.get(prefix + "at"), x.get(prefix + "row"), x.get(prefix + "col")
        if at is not None or row is not None or col is not None:
            rr = int(row) if row is not None else 0
            cc = int(col) if col is not None else 0
            if rr < 0:
                rr += rows
            if cc < 0:
                cc += cols
            if (row is not None and not 0 <= rr < rows) or (col is not None and not 0 <= cc < cols):
                self.fail("%s: %srow / %scol outside its %d x %d" % (what, prefix, prefix, rows, cols))
                return None
            if at is not None:
                flat = [int(i) + n if int(i) < 0 else int(i) for i in at]
            elif row is not None and col is not None:
                flat = [rr * cols + cc]
            elif row is not None:
                flat = [rr * cols + i for i in range(cols)]
            else:
                flat = [i * cols + cc for i in range(rows)]
            for k in flat:
                if not 0 <= k < n:
                    self.fail("%s: element %d is outside its %d" % (what, k, n))
                    return None
            v, idx = [v[k] for k in flat], flat
            n, rows, cols = len(flat), len(flat), 1
        apply = x.get(prefix + "apply")
        if not apply:
            return v, idx, rows, cols
        if apply in ("exp", "log", "sqrt", "neg", "abs"):
            # each element (C's libm: a domain error is a NaN, an overflow an infinity, never raised)
            with np.errstate(all="ignore"):
                a = np.asarray(v, dtype=np.float64)
                a = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt, "neg": np.negative, "abs": np.abs}[apply](a)
            return a.tolist(), None, rows, cols
        if apply == "sort_rows":
            for i in range(rows):
                v[i * cols:(i + 1) * cols] = sorted(v[i * cols:(i + 1) * cols])
            return v, None, rows, cols
        if apply == "transpose":
            t = [0.0] * n
            for i in range(rows):
                for j in range(cols):
                    if i * cols + j < n and j * rows + i < n:
                        t[j * rows + i] = v[i * cols + j]
            return t, None, cols, rows
        # the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows)
        per_row = apply in ("sum_rows", "argmax_rows")
        m, span = (rows, cols) if per_row else (1, n)
        out = []
        for i in range(m):
            p = v[i * span:(i + 1) * span]
            acc, best = 0.0, 0
            for j, e in enumerate(p):  # (left to right, as the C sums)
                if apply == "argmax_rows":
                    if e > p[best]:
                        best = j  # (the first maximum)
                elif apply == "count_nonzero":
                    acc += 1.0 if e != 0.0 else 0.0
                else:
                    acc += e
            out.append(float(best) if apply == "argmax_rows" else float(span) if apply == "count"
                       else ((acc / float(span)) if span > 0 else math.nan) if apply == "mean" else acc)
        return out, None, m, 1

    def other_side(self, x, ref, what):
        """mc_other_side (version 2): the reference read, its ref_* view, then ref_scale a (a * g) and ref_shift b
        (+ b), each its own rounding, then ref_plus / ref_minus another output element by element (one element
        broadcast). None (failed) on a problem."""
        try:
            g = self.read_ref(ref)
        except _Broken as why:
            self.fail(str(why))
            return None
        w = self.view(g, x, "ref_", what)
        if w is None:
            return None
        o = list(w[0])
        if "ref_scale" in x:
            a = _number(x["ref_scale"])
            o = [a * e for e in o]
        if "ref_shift" in x:
            b = _number(x["ref_shift"])
            o = [e + b for e in o]
        for key, minus in (("ref_plus", False), ("ref_minus", True)):
            if key not in x:
                continue
            try:
                h = self.read_ref(x[key])
            except _Broken as why:
                self.fail(str(why))
                return None
            hv = h.values
            if len(hv) != len(o) and len(hv) != 1:
                self.fail("%s: %s holds %d elements, the other side %d" % (what, x[key], len(hv), len(o)))
                return None
            o = [(e - hv[0 if len(hv) == 1 else i]) if minus else (e + hv[0 if len(hv) == 1 else i])
                 for i, e in enumerate(o)]
        return o

    # ---- the calls

    def make(self, cls_name, construct, framework=None):
        """mc_make: the estimator made by name, as the user makes it (its generated class), or through the core by
        name when Python offers no class of that name (its refusal is then the core's). Version 2: "Class.maker" is
        the class's named constructor (`ctor`: SCVI.load); a framework make is `mojolearn_capi.from_framework`
        (mojolearn_estimator_new_framework; lane final-adapt: was SKIPPED, Python offered no framework constructor)."""
        params = self.construct_values(construct)
        for p in _delivered_params(cls_name):
            if isinstance(params.get(p), dict):
                # lane r8-go-py: the C's DICT naming the arrays a later call delivers (LanguageModel(parameters=
                # {name: count}) then load_registry) has no Python form: Python takes those arrays in the constructor,
                # in ONE call. Left out here; the delivering call makes the state again with them (`remake_delivered`)
                del params[p]
        if framework:
            return ml.from_framework(framework.get("framework"), framework.get("model"), framework.get("mode"),
                                     **params)
        if cls_name and "." in cls_name:
            owner, _dot, maker = cls_name.partition(".")
            cls = getattr(gen, owner, None)
            ctor = getattr(cls, maker, None) if isinstance(cls, type) and issubclass(cls, rt._Estimator) else None
            if ctor is None:
                raise _Skipped("%s: Python offers no class %s with the named constructor %s" % (cls_name, owner,
                                                                                               maker))
            return ctor(**params, **absent_as_none(ctor, params, ()))
        cls = getattr(gen, cls_name, None) if cls_name else None
        if isinstance(cls, type) and issubclass(cls, rt._Estimator):
            # lane fix-py-conf: a required constructor argument the case does not give is None (the C's make by name
            # gives no value: GridSearchCV without its param_grid, a block before load_state_dict, WaveletPacket /
            # BatchFeed before the fit that gives their data, see `remake`). (audit fix-py-conf: a VALUE the case does not
            # give is the not-given default, never sent, as mojolearn_estimator_new_named sends none; was None, which the
            # constructor sends as a NONE value the core may read otherwise; only the construct_input data is None)
            data = {(_api()["estimators"].get(cls_name) or {}).get("construct_input")} - {None}
            # (lane r8-go-py, round 8: "Mamba1Block refused: 'object' object has no attribute 'items'", 5 nn3 cases: a
            # constructor's DELIVERED arrays (the class's `_DELIVERED`: nn3's weights, the optimizers' params; the
            # manifest's "delivered_by" values) are data too, None when the case gives none (the C's make by name sends
            # no array block; the arrays come by the "construct_with" call), never the not-given object)
            data |= set(getattr(cls, "_DELIVERED", ())) | set(_delivered_params(cls_name))
            given = dict(params, **absent_as_none(cls, params, data))
            ci = (_api()["estimators"].get(cls_name) or {}).get("construct_input")
            if ci and given.get(ci) is None:
                # w2-python (BatchFeed(batches), p1c_p1c_feed): a class whose constructor takes the fit's data
                # ("construct_input") and is refused without it ("BatchFeed.fit() missing 1 required positional
                # argument: 'batches'", the core's construction) is made in ONE call with the later fit's array, as a
                # Python user makes it: the make is held (`_Held`) and the C's fit makes it (`remake`), its refusal
                # checked there (p1c_p1c_feed_rank3). A class the core makes without its data is made now, as before
                try:
                    return cls(**given)
                except TypeError as e:
                    if "missing 1 required positional argument: '%s'" % ci not in str(e):
                        raise
                    return _Held(cls_name)
            return cls(**given)
        if callable(cls) and cls_name in getattr(gen, "PUBLIC_DEFS", ()):
            # lane fix-convc-audit (the C runner's rule, src/capi/tests/member_cases_run.h `mc_make`): a module-level
            # maker of another class (LanguageModel makes a Sequential, C56) answers a state of the class the core
            # answers, whose methods a later call names (was skipped as "no Python class")
            return cls(**params)
        if params:
            raise _Skipped("%s has no Python class and the case gives construct values (made by name only bare)"
                           % cls_name)
        _construct_by_name(cls_name)  # refuses in the core's words (a served name always has its class)
        raise _Broken("%s is made by the core but has no Python class" % cls_name)

    def method(self, obj, call):
        """mc_method: the public method called with the call's arrays and values as keywords; the answer read by the
        method's output names."""
        kwargs = self.values(call.get("values") or ())
        cls_name = getattr(obj, "_NAME", type(obj).__name__)
        m = api_method(cls_name, call["name"])
        # lane fix-py-conf: each array under the C input it goes to (`to`: x / y / weights are X / y / sample_weight,
        # whatever the record's key), a block key given more than once the list of its arrays in order (the C's ARRAY
        # BLOCK repeats the key per item: MultiLabelBinarizer's label sets), then under the method's Python names
        # (`python_inputs`: Cholesky.fit(A), MoEBlock.forward(x), the survival fitters' durations; was every key as
        # given: "got an unexpected keyword argument 'X'")
        c_args, repeated = {}, set()
        for a in call.get("arrays") or ():
            key = _TO_INPUT.get(a.get("to"), a["key"])
            value = self.array(a)
            if key == "X" and "X" in (m.get("input_names") or {}) and len(a.get("shape") or ()) == 1 \
                    and np.ndim(value) == 2:
                # an X Python names otherwise (LabelEncoder's y, a signal, ids) is passed as the record gives it, a
                # vector: the C's n x 1 descriptor of a rank-1 X is the C's layout, not the Python caller's
                # ("LabelEncoder writes 4 x 1 int32 values into dst")
                value = np.ravel(value)
            if key in c_args:
                if key not in repeated:
                    c_args[key] = [c_args[key]]
                    repeated.add(key)
                c_args[key].append(value)
            else:
                c_args[key] = value
        for a in m.get("arrays") or ():
            # a variadic block array (Program.run(*arrays)) given once is still its list
            if a.get("variadic") and a["name"] in c_args and a["name"] not in repeated:
                c_args[a["name"]] = [c_args[a["name"]]]
        for spec in (m.get("python_ragged") or {}).values():
            # (w5-python: a ragged input's LABEL-SET form, its values key given per sample with no counts, given ONCE is
            # one sample's set, Python's list of one (MultiLabelBinarizer.transform([[4, 1]])); was the array itself,
            # read as two samples of no shape)
            values = spec.get("values")
            if spec.get("counts") not in c_args and values in c_args and values not in repeated:
                c_args[values] = [c_args[values]]
        classes = call.get("classes")
        # (audit fix-py-conf: only a COUNT of class codes, classes > 0. MOJOLEARN_CLASSES_GIVEN (-2: "y as the caller
        # holds it", member_cases_run.h passes it to mojolearn_member_fit as is) and MOJOLEARN_CLASSES_LABELS (-1) are
        # Python's own form, y passed as given; -2 was skipped here (range(-2) is empty), and the case's later calls
        # then read the unfitted state: "DecisionTree member is not fitted yet", BayesianRidge, RadiusNeighbors ...)
        if classes is not None and classes > 0:
            # the C's count of class codes (y holds codes 0 .. classes-1). Python passes y as the caller holds it and
            # the core encodes the labels (MOJOLEARN_CLASSES_GIVEN, Python's only form): the same fit exactly when y
            # holds every code 0 .. classes-1 (lane mrun2-py: was a skip of every such case); else SKIPPED
            y = c_args.get("y")
            try:
                present = sorted({float(e) for e in np.ravel(np.asarray(y)).tolist()}) if y is not None else None
            except (TypeError, ValueError):
                present = None  # (y of text: no codes)
            if present != [float(k) for k in range(int(classes))]:
                raise _Skipped("the fit's classes word %d (the C count of class codes) with y holding codes %s: "
                               "Python passes labels, which the core encodes (MOJOLEARN_CLASSES_GIVEN, Python's only "
                               "form), so a class y does not hold has no Python form" % (classes, present))
            if np.asarray(y).dtype.kind == "f":
                # the C's class CODES are integers (y holds 0 .. classes-1): Python's labels of them are int64, so the
                # predictions come back as integer labels as the C's codes do (lane fix-py-conf: float labels made
                # float predictions, which metrics.accuracy_score refuses in the core's words)
                c_args["y"] = np.asarray(y).astype(np.int64)
        kwargs.update(python_inputs(m, c_args))
        # the method under Python's name (the manifest's "python_name": LearningRateTable's call is __call__); an
        # unknown method: Python's AttributeError, the call's refusal
        name = call["name"] if hasattr(obj, call["name"]) else (m.get("python_name") or call["name"])
        bound = getattr(obj, name)
        # a required argument the case does not give is None (the C passes NULL: IPWEstimator.fit's optional X)
        kwargs = _dict_argument(bound, kwargs)
        kwargs.update(absent_as_none(bound, kwargs, method_data(m)))
        star = next((a["name"] for a in m.get("arrays") or () if a.get("variadic")), None)
        returned = call_with_star(bound, kwargs, star)
        steps_form = m.get("python_answer") if isinstance(m.get("python_answer"), dict) else None
        if steps_form and steps_form.get("form") == "none" and returned is None and call.get("expect"):
            # (w17-python, conv_b.p3rand_streams_load_state_dict: python_answer "none", RandomStream.load_state_dict
            # returns None as the old package's did.) lane w21-audit: the C's outputs are the state the call left
            # ("the counter now held"), which Python spells as the object's state_dict() fields of those names: read
            # there and checked. Only an output state_dict does not hold is SKIPPED with the reason, never failed
            wanted = [e.get("of", "") for e in call["expect"]]
            held = obj.state_dict() if callable(getattr(obj, "state_dict", None)) else None
            if isinstance(held, dict) and all(w in held for w in wanted):
                return _Fields(tuple((w, np.asarray(held[w])) for w in wanted))
            raise _Skipped("Python's %s answers None (python_answer 'none'): the C's outputs %s have no Python value"
                           % (call["name"], ", ".join(e.get("of", "") for e in call["expect"])))
        if steps_form and steps_form.get("form") == "steps" and isinstance(returned, types.GeneratorType):
            # (w17-python, conv_a.p3lm1_corpus_batches: python_answer "steps", TokenBatches.prefetch's lazy (step, ids)
            # pairs, is the C's ONE call's two outputs: the steps in order under "index", every step's ids one after the
            # other under "values", as the C reads its RESULT; was read as a splitter's pairs "0" / "1")
            pairs = list(returned)
            return _Fields(((steps_form["index"], np.array([s for s, _ in pairs], dtype=np.int64)),
                            (steps_form["values"], np.concatenate([np.ravel(np.asarray(v)) for _, v in pairs])
                             if pairs else np.empty(0, dtype=np.int32))))
        if isinstance(returned, (types.GeneratorType, _LIST_ITERATOR)):
            # (w5-python: Python's split answers an iterator of (train, test), lazily for LeavePOut, which refuses at its
            # first next() as scikit-learn's generator does; the C's split answers every split at once, so the iterator
            # is run here, its refusal the call's, its pairs read as "<k>.0" / "<k>.1" (py265: was the iterator object)
            return _Fields((str(k), pair) for k, pair in enumerate(returned))
        return _answer_fields(obj, call["name"], returned)

    def changes_state(self, call):
        """Whether `call` changes the state it is made on: set_params, or a method the manifest names a FIT / PARTIAL_FIT
        (mc_method's mojolearn_member_fit and the fits through member_call_named)."""
        if call.get("op") == "set_params":
            return True
        if call.get("op") != "method":
            return False
        obj = self.states.get(call.get("on") or "$self")
        cls_name = getattr(obj, "_NAME", type(obj).__name__) if obj is not None else ""
        return api_method(cls_name, call.get("name")).get("op") in ("FIT", "PARTIAL_FIT")

    def takes_at_construction(self, obj, call):
        """Whether this call is the C's fit of a class whose Python constructor takes the fit's data (the manifest's
        "construct_input") and offers no such method."""
        cls_name = getattr(obj, "_NAME", type(obj).__name__)
        e = _api()["estimators"].get(cls_name) or {}
        return (bool(e.get("construct_input")) and call.get("name") == "fit"
                and (isinstance(obj, _Held) or not hasattr(obj, "fit")) and id(obj) in self.made)

    def remake(self, obj, call):
        """The state made again by its class with the construct values it was made with and the fit's one array as the
        constructor's construct_input (the Python form of the C's make then fit)."""
        cls_name, construct = self.made[id(obj)]
        e = _api()["estimators"][getattr(obj, "_NAME", type(obj).__name__)]
        arrays = call.get("arrays") or ()
        if len(arrays) != 1:
            raise _Broken("fit of %s: %d arrays, its constructor takes one (%s)" % (cls_name, len(arrays),
                                                                                   e["construct_input"]))
        # (w27-python, csmoke_a.w22_wavelet_packet_set_params_axis_needs_a_new_fit call 7: a state already made carries
        # the set_params given since its make (set_params(axis=0) then fit decomposes the columns), as a Python user
        # makes it again: Cls(X, **wp.get_params()). Was the make's construct values, which dropped axis=0 and fitted
        # the rows again. A held make (`_Held`) has no params of its own: its construct values)
        params = (self.construct_values(construct) if isinstance(obj, _Held)
                  else dict(obj.get_params(deep=False)))
        params.update(self.values(call.get("values") or ()))
        params[e["construct_input"]] = self.array(arrays[0])
        state = getattr(gen, cls_name)(**params)
        self.made[id(state)] = (cls_name, construct)
        return state

    def delivered_here(self, obj, call):
        """lane r8-go-py: the constructor parameter whose arrays this call delivers, when the state was made with the
        C's DICT naming them (`make` left it out: Python takes them in the constructor), else None."""
        made = self.made.get(id(obj))
        if made is None or call.get("op") != "method":
            return None
        cls_name, construct = made
        for p, by in _delivered_params(cls_name).items():
            if by == call.get("name") and any(c.get("param") == p and c.get("kind") == "dict" for c in construct):
                return p
        return None

    def remake_delivered(self, obj, call, param):
        """The state made again as Python makes it in ONE call: its construct values, `param` the dict {key: array} of
        this call's arrays (the C's make with the DICT, then the delivering call). A refusal of the delivery is then
        the constructor's, in the core's words."""
        cls_name, construct = self.made[id(obj)]
        params = self.construct_values(construct)
        params[param] = {a["key"]: self.array(a) for a in call.get("arrays") or ()}
        state = getattr(gen, cls_name)(**params)
        self.made[id(state)] = (cls_name, construct)
        return state

    def function(self, call):
        """mc_function (version 2 `function`): the public function by its path, called as the user calls it (every
        array and value as a keyword; an ARRAY LIST's items in order, `case_arrays`' rule; *arrays positional,
        `call_function`); its answer read by the function's output names (`_function_fields`). A path Python does
        not offer is the call's refusal (AttributeError, as an unknown method)."""
        path = python_path(call["name"])  # (lane owed-py: an alias class's method is its target's)
        fn = function_of(path)
        if fn is None:
            raise AttributeError("mojolearn_capi offers no function %s" % path)
        kwargs = case_arrays(call, path, self.array)  # (w5-python: the function cases' one rule; was a copy of it here)
        kwargs.update(self.values(call.get("values") or ()))
        # lane fix-py-conf: the Python function's form of the C arguments, absent required ones None (`function_kwargs`'
        # rules); a case giving the C parts of a value Python takes whole is SKIPPED with that reason
        kwargs = python_function_args(path, kwargs)
        why = parts_left(path, fn, kwargs)
        if why:
            raise _Skipped(why)
        star = slot_of(path).star
        kwargs.update({k: v for k, v in absent_as_none(fn, kwargs, function_data(path)).items() if k != star})
        # (w2-python: the outputs the case reads of this call, so an answer of the outputs present for these values is
        # named by them, as the function cases name it: fn673's zpk (z, p, k) tuple, fn680's sos alone)
        return _function_fields(path, call_function(fn, path, kwargs), _wanted_outputs(self.r, call))

    def run_call(self, k, call):
        """mc_call: one call, then the refusal that applies here or else every expectation that applies."""
        self.call, self.op = k, call.get("op") or "?"
        op, as_name = call.get("op"), call.get("as") or None
        obj = None
        if op not in ("make", "load", "function", "state_load"):
            obj = self.state(call.get("on") or "$self")
        refusal = self.refusal_here(call.get("refusal"))
        error, fields, state, blob = None, None, None, None
        try:
            delivered = self.delivered_here(obj, call) if op == "method" else None
            if delivered is not None:
                # lane r8-go-py (round 8: "LanguageModel refused: parameters must be a flat registry vector or a dict
                # of the registry's tensors"): the C's delivering call is Python's constructor given the arrays
                self.states[call.get("on") or "$self"] = self.remake_delivered(obj, call, delivered)
                fields = _Fields()
            elif op == "method" and self.takes_at_construction(obj, call):
                # lane fix-py-conf: the C's fit of a class whose Python constructor takes that data ("construct_input":
                # WaveletPacket(data), BatchFeed(batches)) is Python's constructor with it: the state made again
                self.states[call.get("on") or "$self"] = self.remake(obj, call)
                fields = _Fields()
            elif op == "method":
                fields = self.method(obj, call)
            elif op == "attribute":
                cls = type(obj)
                if call["name"] in getattr(cls, "_PARAMS", ()) and call["name"] not in getattr(cls, "_ATTRIBUTE_NAMES", ()):
                    # (w17-python, core_forms.core_forms_stl_result_object calls 1-2: the C's FITTED attribute whose name
                    # Python's class spells as a constructor parameter (statsmodels' STL(seasonal=7, trend=None); the
                    # fitted seasonal / trend are DecomposeResult's, read in call 0) has no Python spelling on the object;
                    # was read as the parameter, "1 elements against 12")
                    raise _Skipped("%s.%s is a constructor parameter in Python; the C's fitted attribute of that name has "
                                   "no Python spelling on the object" % (getattr(obj, "_NAME", cls.__name__), call["name"]))
                fields = {call["name"]: _attribute_path(obj, call["name"])}
            elif op == "digest":
                fields = {"digest": obj.fitted_digest()}
            elif op == "save":
                blob = obj.save_bytes()
                fields = {"format": _model_format(blob), "length": len(blob)}
            elif op == "load":
                if call.get("on") in self.skipped_names:
                    raise _Skipped("it uses %s, which a skipped call makes" % call.get("on"))
                data = self.blobs.get(call.get("on"))
                if data is None:
                    raise _Broken("load %s: no saved bytes (the save refused, or never made)" % call.get("on"))
                state = ml.load_model(data)
            elif op == "make":
                state = self.make(call.get("name"), call.get("construct") or (), call.get("framework"))
                self.made[id(state)] = (call.get("name"), call.get("construct") or ())
            elif op == "clone":
                state = obj.__sklearn_clone__()
            elif op == "set_params":
                obj.set_params(**self.values(call.get("values") or ()))
            elif op == "function":
                fields = self.function(call)  # version 2
            elif op == "result":
                # version 2: a handle-valued attribute (mojolearn_estimator_result), its estimators and their family
                value = getattr(obj, call["name"])
                fields = _Fields({call["name"]: value})
                held = _Field(value).states
                if held is not None:
                    fields["family"] = np.asarray([e.__dict__.get("_family", -1) for e in held], dtype=np.int64)
            elif op == "training_digest":
                fields = {"digest": obj.fitted_training_digest()}  # version 2 (mojolearn_member_training_digest)
            elif op == "get_param":
                fields = _core_get_param(obj, call["name"])  # version 2
            elif op in _CORE_FORM_OPS:
                # lane adopt-py (core-forms-ADOPT.md): the core's whole answers through the adapter's own readers
                fields, state, blob = _core_form_call(self, obj, call)
            else:
                raise _Broken("an op %r this runner does not know" % op)
        except (_Broken, _Skipped):
            raise
        except Exception as e:  # the library's refusal (the core's words, or Python's for an unknown name)
            error = e
        if refusal is not None and error is None and refusal.get("or_served"):
            refusal = None  # version 2 `or_served`: served, so its expectations are checked
        if refusal is not None:
            self.check_refusal(error, refusal)
            return
        if error is not None:
            self.fail("%s refused: %s" % (call.get("name") or op, rt.core_text(error)))
            return
        for x in call.get("expect") or ():
            self.expect(fields or {}, x)
        if call.get("states"):
            self.take_states(fields or {}, call["states"])  # version 2
        if as_name is None:
            return
        if state is not None:
            self.states[as_name] = state
        elif fields is not None:
            self.outputs[as_name] = fields
            if blob is not None:
                self.blobs[as_name] = blob

    def take_states(self, fields, taken):
        """mc_take_states (version 2 `states`): each {of, at, as} of the call's answer taken as a state of the case:
        Python answers a state output as its estimator (a list of them), item `at` (the adapter wraps the core's
        handle, or family / handle pairs, as an object of the state's class; it frees it when it is collected)."""
        for s in taken:
            try:
                f = self.read(fields, s["of"])
            except _Broken as why:
                self.fail(str(why))
                continue
            at = int(s.get("at") or 0)
            if f.states is None or not 0 <= at < len(f.states):
                self.fail("states: %s holds no state at %d (Python answers %s)" % (s["of"], at, type(f.obj).__name__))
                continue
            self.states[s["as"]] = f.states[at]

    def run(self):
        """mc_run_case: the files, the make of $self (its refusal checked there), then every call in order. Returns
        False when the case is of another column."""
        r = self.r
        if not _member_column_matches(r.get("column")):
            return False
        # version 2 (mc_word_known): every word the case uses must be one this runner implements, so a partly updated
        # runner never passes a case by ignoring a key
        pending = [w for w in r.get("words") or () if w in _CORE_FORMS_PENDING]
        if pending:
            # audit core-forms: SKIPPED with the reason (pytest counts and prints it) until Python's adoption lane
            # teaches the word; then it moves to _KNOWN_WORDS
            raise _Skipped("word %s: a core-forms word this runner learns with Python's adoption of the core's answers "
                           "(core-forms-ADOPT.md)" % pending[0])
        unknown = [w for w in r.get("words") or () if w not in _KNOWN_WORDS]
        if unknown:
            self.fail("a word this runner does not implement: %s" % ", ".join(unknown))
            return True
        os.makedirs(CASE_DIR, exist_ok=True)
        for f in r.get("files") or ():  # mc_files
            path = os.path.join(CASE_DIR, f["name"])
            if f.get("hex"):
                with open(path, "wb") as fp:  # version 2 `hex`: the file's bytes
                    fp.write(bytes.fromhex(f["hex"]))
                continue
            with open(path, "w", encoding="utf-8", newline="") as fp:
                fp.write(f["text"])
        if r.get("estimator") is not None:
            refusal = self.refusal_here(r.get("refusal"))
            error = None
            try:
                self.states["$self"] = self.make(r["estimator"], r.get("construct") or ())
                self.made[id(self.states["$self"])] = (r["estimator"], r.get("construct") or ())
            except (_Broken, _Skipped):
                raise
            except Exception as e:
                error = e
            if refusal is not None and error is None and refusal.get("or_served"):
                refusal = None  # version 2 `or_served`: made, so its calls run
            if refusal is not None:
                self.check_refusal(error, refusal)
                return True
            if error is not None:
                self.fail("%s refused: %s" % (r["estimator"], rt.core_text(error)))
                return True
        for k, call in enumerate(r.get("calls") or ()):
            try:
                self.run_call(k, call)
            except _Skipped as why:
                self.skip(str(why))
                # what this call would have made: a later call using it is skipped with it, never failed
                self.skipped_names.update(n for n in [call.get("as")] + [s.get("as") for s in call.get("states") or ()]
                                          if n)
                if self.changes_state(call):
                    # (audit fix-py-conf: a skipped fit / partial_fit / set_params would have changed its state, so a
                    # later call on that state is skipped with it, never run on the state the skip left: the C ran the
                    # fit, and a later read of an unfitted state failed here "not fitted yet")
                    self.skipped_names.add(call.get("on") or "$self")
            except _Broken as why:
                self.fail(str(why))
        return True


def _attribute_path(obj, name):
    """mc_attribute_field's attribute as Python reads it: getattr(obj, name), or for a dotted C name of a submodule's
    attribute ("lin_l.grad_bias_" of SAGEConv) its parts in turn (obj.lin_l.grad_bias_). lane fix-py-conf."""
    if "." in name and not hasattr(obj, name):
        # (lane w14-core: the generated class spells a dotted core name with "__" (adapter_templates/names.py: SAGEConv's
        # `lin_l.grad_bias_` is `lin_l__grad_bias_`); that spelling first, then the parts in turn)
        spelled = name.replace(".", "__")
        if hasattr(type(obj), spelled):
            return getattr(obj, spelled)
        for part in name.split("."):  # driver-loop: over the dotted name's parts
            obj = getattr(obj, part)
        return obj
    return getattr(obj, name)


_NOT_FOUND = object()


def _walk_dotted(fields, name):
    """mc_read's DOTTED NAME (docs/plans/CONFORMANCE_MEMBER_CASES.md section 5, "Names of nested outputs"): the core
    names a method's list output's items "<output>.<j>" (core/member_result.mojo THE LIST-OF-ARRAYS RESULT FORM) and a
    RESULT read of one value (an attribute, `result`) its items "<j>" from the root; the adapter answers the nested
    value. The first part names an output (a call answering one value: its own name, or the path starts inside it when
    the first part is an item number); each further part indexes a list / tuple (0-based) or keys a mapping. Answers
    _NOT_FOUND when the path does not resolve (the caller then reports the output missing)."""
    parts = name.split(".")
    if parts[0] in fields:
        value, rest = fields[parts[0]], parts[1:]
    elif len(fields) == 1:
        value = next(iter(fields.values()))
        rest = parts if parts[0].isdigit() else parts[1:]
    else:
        return _NOT_FOUND
    if not rest:
        return _NOT_FOUND
    for p in rest:  # small-loop(a dotted name's few parts)
        if isinstance(value, dict) and p in value:
            value = value[p]
        elif isinstance(value, (list, tuple)) and p.isdigit() and int(p) < len(value):
            value = value[int(p)]
        elif isinstance(value, dict) and p.isdigit() and int(p) in value:
            value = value[int(p)]  # (a mapping of integer keys: the grammar's digit segment, torch's state[0])
        elif isinstance(value, tuple) and p in getattr(value, "_fields", ()):
            value = getattr(value, p)  # (lane r8-go-py: a named tuple's field: SparseOutput's data / indices / indptr)
        elif (not isinstance(value, (list, tuple, dict, str, bytes, np.ndarray, np.generic, rt._Estimator))
              and value is not None and hasattr(value, p)):
            # (audit fix-py-conf: section 5 "keys a mapping / struct": a result object's or record's field by name)
            value = getattr(value, p)
        else:
            return _NOT_FOUND
    return value


class _Fields(dict):
    """A call's outputs by name; `tensors` the names of its tensor-id outputs (no data: `of: ""` reads the one data
    output, as the C RESULT of a call without a session holds no tensor field); `path` a function call's path (its
    list outputs' items read by field name, version 2)."""

    tensors = ()
    path = None


def _dict_argument(fn, kwargs):
    """The C's NAMED ARRAY BLOCK as Python's one dict argument (w2-python; mc_method passes the arrays by their keys:
    load_state_dict's "norm.weight", MoEBlock.set_weights' "router"): when the method takes no **kwargs, the keywords
    it has no parameter for become ONE dict under its one required parameter not given (state_dict, sd), as a Python
    user calls block.load_state_dict({name: array}); was spread as keywords ("got an unexpected keyword argument
    'norm.weight'"). Any other call is as given."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs
    # (only the call's ARRAYS: an unknown keyword a case gives as a value stays a keyword, refused as Python refuses it)
    loose = [k for k in kwargs if k not in params and isinstance(kwargs[k], np.ndarray)]
    free = [n for n, p in params.items() if n not in kwargs and p.default is p.empty
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    if not loose or len(free) != 1:
        return kwargs
    out = {k: v for k, v in kwargs.items() if k in params}
    out[free[0]] = {k: kwargs[k] for k in loose}
    return out


def _output_head(path):
    """An output path's first name: "graph" of "graph.indptr", "path" of "path[0]"."""
    return path.split(".", 1)[0].split("[", 1)[0]


def _wanted_outputs(record, call):
    """The outputs a member case reads of one function call: its expectations' "of" (a member expectation names its
    output by "of", never "name": w5-python, the w2-python reading of "name" found none, so fn680's sos alone was named
    b, qr's R named Q), and every later "<as>.<output>" reference to its answer ($b.sos)."""
    heads = [_output_head(x.get("of") or "") for x in call.get("expect") or ()]
    alias = call.get("as")
    if alias:
        prefix, stack = alias + ".", [record.get("calls") or ()]
        while stack:  # driver-loop: over the case's JSON values
            v = stack.pop()
            if isinstance(v, dict):
                stack.extend(v.values())
            elif isinstance(v, list):
                stack.extend(v)
            elif isinstance(v, str) and v.startswith(prefix):
                heads.append(_output_head(v[len(prefix):]))
    return tuple(h for h in heads if h)


def _function_fields(path, returned, wanted=()):
    """mc_function's answer (version 2): a function's Python return as {output name: value}, by the function's output
    names as the function cases read them (`by_name`): a result class (a dict of its fields) or a result object by
    its fields, a named tuple / tuple by position, one output by its name (else "")."""
    names = slot_of(path).out_names
    if isinstance(returned, rt._Record):
        fields = _Fields(_record_fields(slot_of(path), returned))
    elif isinstance(returned, rt._ResultObject):
        fields = _Fields(_result_object_fields(returned))
    else:
        d = by_name(path, returned, wanted)
        if isinstance(d, dict) and slot_of(path).python_result is not None \
                and isinstance(returned, (dict, types.SimpleNamespace)):
            # a dict / namespace answer (cross_validate) holds keys no output names (test_<name> of several scorers)
            # and nested places ("indices"): read as the C reads its RESULT (was the whole dict as one unnamed output,
            # so every expectation of such a call read the dict and every `absent` failed)
            fields = _Fields(_python_dict_fields(slot_of(path), d))
        elif isinstance(d, dict) and len(names) != 1 and (set(d) <= set(names) or slot_of(path).star is not None):
            fields = _Fields(d)
        else:
            fields = _Fields({(names[0] if len(names) == 1 else ""): returned})
    fields.path = path
    return fields


def _python_dict_fields(slot, d):
    """A dict / namespace answer (the manifest's "python_result") by the names the C reads in its RESULT: every key as
    it is, and each output Python holds at a nested place ("python_in": cross_validate's indices["train"], one array
    per fold) under its own name too, so "indices_train.0" reads fold 0's rows as in C. An output the call did not
    answer is no key (`absent`)."""
    fields = dict(d)
    for name in slot.out_names:  # small-loop(the function's outputs)
        place = slot.forms.get(name, {}).get("python_in")
        if not place or name in fields:
            continue
        part = fields.get(place[0])
        if isinstance(part, dict) and place[1] in part:
            fields[name] = part[place[1]]
        elif isinstance(part, tuple) and isinstance(place[1], int) and 0 <= place[1] < len(part):
            fields[name] = part[place[1]]
    return fields


def _result_object_fields(returned):
    """A result object's fields that it holds (an output the call did not answer is no field: `absent`)."""
    missing = object()
    out = {}
    for n in type(returned).__slots__:  # driver-loop: over the result class's fields
        value = getattr(returned, n, missing)
        if value is not missing:
            out[n] = value
    return out


def _core_get_param(obj, key):
    """mc_call "get_param" (version 2): the core's answer for get_params()[key] through the adapter's binding of
    mojolearn_estimator_get_param (the length first, then the text): kind (the MOJOLEARN_VALUE_* code), number,
    integer, handle and text, the C fields the case reads. Python's public get_params answers Python values, and a
    kind is the C interface's word, so the binding is read here as the C runner reads it (test tooling, under the
    estimator's lock as the adapter's own `_core_param`)."""
    kind, number, integer = rt.c_int64(-1), rt.ctypes.c_double(0.0), rt.c_int64(0)
    length, handle = rt.c_int64(0), rt.c_int64(0)
    kb = key.encode("utf-8")
    with obj._lock:
        h = obj._live()
        rc = rt._get_param(h, kb, rt.byref(kind), rt.byref(number), rt.byref(integer), None, 0, rt.byref(length),
                           rt.byref(handle))
        if rc:
            rt._raise("estimator_get_param", rc)
        text = ""
        if length.value > 0:
            buf = rt.ctypes.create_string_buffer(length.value + 1)
            rc = rt._get_param(h, kb, rt.byref(kind), rt.byref(number), rt.byref(integer), rt.ctypes.addressof(buf),
                               length.value + 1, rt.byref(length), rt.byref(handle))
            if rc:
                rt._raise("estimator_get_param", rc)
            text = buf.raw[:length.value].decode("utf-8")
    return _Fields(kind=float(kind.value), number=number.value, integer=float(integer.value),
                   handle=float(handle.value), text=text)


def _core_form_call(case, obj, call):
    """Lane adopt-py (core-forms-ADOPT.md; the C runner's member_cases_run.h ops): one core-forms call through the
    adapter's own readers of the core's answers. Returns (fields, state, blob).
      present       the attribute's ANSWER (mojolearn_estimator_present, `_read_result(present=True)`): a value as
                    {name: value}, a composed object's fields as they are
      get_params    get_params(deep) whole (mojolearn_estimator_get_params, `_core_params`)
      closed        the class's closed words AS A REFUSAL (closed_text buf NULL, cap -1) read in their parts
                    (mojolearn_core_last_error_result, `_text_of_error`): kind, message (the class word kept), text
      items_refuse  mojolearn_estimator_attribute_items with MOJOLEARN_ITEMS_REFUSE: the core's refusal raised
      state_save    the state blob (`state_bytes`) and the class it holds (mojolearn_state_class), its length
      state_load    a state from an earlier blob with NO class expected, wrapped in the class it names
      attribute_cm  the attribute read COLUMN-MAJOR (float64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, any rank), turned back to
                    row-major here so it compares with a row-major read
    Test tooling: the bindings are read as the C runner reads them."""
    op, name = call.get("op"), call.get("name") or ""
    if op == "present":
        value = obj._read_result(name.encode("utf-8"), present=True)
        return (_Fields(value) if isinstance(value, dict) else _Fields({name: value})), None, None
    if op == "get_params":
        return _Fields(obj._core_params(name == "deep")), None, None
    if op == "closed":
        rc = rt._estimator_closed_text(obj._NAME_B, None, -1, None)
        refusal = rt._text_of_error("estimator_closed_text", rc)
        return _Fields(kind=refusal.kind, message=refusal.body, text=refusal.text), None, None
    if op == "items_refuse":
        items = rt.c_int64(-2)  # MOJOLEARN_ITEMS_REFUSE
        with obj._lock:
            rc = rt._C["mojolearn_estimator_attribute_items"](obj._NAME_B, obj._live(), name.encode("utf-8"),
                                                               rt.byref(items))
            if rc:
                rt._raise("estimator_attribute_items", rc)
        return _Fields(items=float(items.value)), None, None
    if op == "state_save":
        blob = obj.state_bytes()
        src = rt.ctypes.create_string_buffer(blob, max(len(blob), 1))
        cls = rt._text_answer(rt._C["mojolearn_state_class"], "state_class", (rt.ctypes.addressof(src), len(blob)))
        return _Fields({"class": cls, "length": float(len(blob))}), None, blob
    if op == "state_load":
        on = call.get("on")
        if on in case.skipped_names:
            raise _Skipped("it uses %s, which a skipped call makes" % on)
        blob = case.blobs.get(on)
        if blob is None:
            raise _Broken("state_load %s: no saved blob (the save refused, or never made)" % on)
        src = rt.ctypes.create_string_buffer(blob, max(len(blob), 1))
        family, state = rt.c_int64(-1), rt.c_int64(0)
        rc = rt._state_load(rt.ctypes.addressof(src), len(blob), rt.DEVICE_DEFAULT, None, rt.byref(family),
                            rt.byref(state))
        if rc:
            rt._raise("state_load", rc)
        return None, rt._wrap_state(family.value, state.value), None
    # attribute_cm
    key = name.encode("utf-8")
    with obj._lock:
        h = obj._live()
        rk, full = rt.c_int64(), (rt.c_int64 * 8)()
        rc = rt._attribute_shape_n(obj._NAME_B, h, key, rt.byref(rk), full, 8)
        if rc:
            rt._raise("attribute_shape_n", rc)
        shape = tuple(full[j] for j in range(rk.value))
        out = np.zeros(int(np.prod(shape)) if shape else 1, dtype=np.float64)
        rows, cols, dtype = rt.c_int64(), rt.c_int64(), rt.c_int64()
        rc = rt._attribute(obj._NAME_B, h, key, out.ctypes.data, out.nbytes, rt.DTYPE_F64 | rt.LAYOUT_COLUMN_MAJOR,
                           rt.byref(rows), rt.byref(cols), rt.byref(dtype))
        if rc:
            rt._raise("attribute", rc)
    return _Fields({name: out.reshape(shape[::-1]).transpose() if shape else out[0]}), None, None


def _slot_of_method(cls_name, method):
    """The generated method slot of `cls_name.method` (its output names), or None."""
    slot = getattr(gen, "_M_%s_%s" % (cls_name, method), None)
    if slot is not None:
        return slot
    key, name = cls_name.encode("utf-8"), method.encode("utf-8")
    for s in gen._METHODS:  # driver-loop: over the generated method slots (a name the attribute form misses)
        if s.estimator == key and s.name == name:
            return s
    return None


#: the iterator a splitter's split answers (the runtime's `iter(made)`, flat "iter")
_LIST_ITERATOR = type(iter([]))


def _answer_fields(obj, method, returned):
    """A method's Python answer as {output name: value} (mc_read's RESULT fields): the estimator itself (a fit) or
    None answers nothing; a named tuple or a tuple of the method's outputs by name; a result object by its
    attributes; a dict of output names as it is; one value under the method's one output name (else "")."""
    if returned is None or returned is obj:
        return _Fields()
    slot = _slot_of_method(getattr(obj, "_NAME", type(obj).__name__), method)
    names, tensors = (), ()
    if slot is not None and slot.out_specs:
        specs = [s for s in slot.out_specs if s[1] not in ("self", "none")]
        names = tuple(s[0] for s in specs)
        tensors = tuple(s[0] for s in specs if s[1] in ("tensor", "tensors"))
    elif slot is not None:
        names = tuple(slot.outputs)
    if isinstance(returned, tuple) and hasattr(returned, "_fields"):
        fields = _Fields(zip(names if len(names) == len(returned) else returned._fields, returned))
    elif isinstance(returned, rt._ResultObject):
        fields = _Fields(_result_object_fields(returned))  # (a field the call did not answer is none: `absent`)
        # lane adopt-py (core-forms B2, case word named_fit): the object's class, as the core names it in the fit's
        # RESULT ("@result_class")
        fields["@result_class"] = type(returned).__name__
    elif isinstance(returned, tuple) and len(names) == len(returned) and len(names) > 1:
        fields = _Fields(zip(names, returned))
    elif isinstance(returned, dict) and names and set(returned) <= set(names):
        fields = _Fields(returned)
    elif isinstance(returned, rt._Node) or (isinstance(returned, list) and returned
                                            and all(isinstance(n, rt._Node) for n in returned)):
        # (w10-python, fn683: WaveletPacket's node answer, python_answer "node(s)": each output the node(s) hold by its
        # attribute, path / data, as the C reads the RESULT's fields; was the node list as one output, read as the
        # nodes' reprs "aa: ()")
        nodes = returned if isinstance(returned, list) else None
        fields = _Fields((n, [getattr(o, n) for o in nodes] if nodes is not None else getattr(returned, n))
                         for n in names if hasattr(returned if nodes is None else nodes[0], n))
    else:
        fields = _Fields({(names[0] if len(names) == 1 else ""): returned})
    fields.tensors = tensors
    return fields


def _model_format(blob):
    """mojolearn_model_format over a save's bytes, through the adapter's binding of it (the Python package offers no
    public reader of a model file's format tag: PRODUCT GAP, lane mrun-py RESULT)."""
    length = rt.c_int64(0)
    data = bytes(blob)
    src = rt.ctypes.create_string_buffer(data, max(len(data), 1))
    rc = rt._model_format(rt.ctypes.addressof(src), len(data), None, 0, rt.byref(length))
    if rc:
        rt._raise("model_format", rc)
    buf = rt.ctypes.create_string_buffer(max(length.value, 1) + 1)
    rc = rt._model_format(rt.ctypes.addressof(src), len(data), rt.ctypes.addressof(buf), length.value + 1,
                          rt.byref(length))
    if rc:
        rt._raise("model_format", rc)
    return buf.raw[:length.value].decode("utf-8").rstrip("\0")


def _expect_text(f, want):
    """The `text` word (mc_expect): a TEXT output's first value is exactly `want`; a JSON output the adapter decoded
    equals `want` decoded (the same value; Python holds no bytes of it)."""
    if f.json is not None:
        try:
            return f.json == json.loads(want)
        except ValueError:
            return False
    if f.texts and f.texts[0] == want:
        return True
    # w2-python (HFConfig.get's value, csmoke_b.p3lm3_hfconfig_from_text): a JSON output the adapter decoded to ONE
    # plain value is that value: the number 32 for the text "32", the str x for the JSON text "x" (quoted); was "(no
    # text)" / x against "x"
    try:
        decoded = json.loads(want)
    except ValueError:
        return False
    if isinstance(decoded, str):
        return bool(f.texts) and f.texts[0] == decoded
    return (isinstance(decoded, (int, float)) and not isinstance(decoded, bool) and f.texts is None
            and isinstance(f.obj, (int, float, np.integer, np.floating)) and f.obj == decoded)


MEMBER_CASES = list(C.MEMBER_CASES)
MEMBER_IDS = ["%s.%s" % (m.get("lane"), m.get("name")) for m in MEMBER_CASES]


@pytest.mark.parametrize("record", MEMBER_CASES, ids=MEMBER_IDS)
def test_member_case(record):
    """One M record (member_cases_case / mc_run_case): replayed through the public Python classes; every failure
    named (lane.name, call index, op); a word Python cannot run SKIPPED by name; a case of another column skipped."""
    case = _MemberCase(record)
    try:
        ran = case.run()
    except _Skipped as why:
        pytest.skip("member case %s: SKIPPED %s" % (case.label, why))
    except _Broken as why:
        case.fail(str(why))
        ran = True
    if case.failures:
        pytest.fail("\n".join(case.failures + case.skipped), pytrace=False)
    if not ran:
        pytest.skip("member case %s is of the column %s (this library: %s %s)"
                    % (case.label, record.get("column"), COLUMN["device"], COLUMN["numeric_mode"]))
    if case.skipped:
        pytest.skip("\n".join(case.skipped))
