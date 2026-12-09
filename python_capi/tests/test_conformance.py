# SPDX-License-Identifier: Apache-2.0
"""Replay of the language-neutral conformance cases (the ONE shared case file src/capi/tests/conformance.cases, written
by tools/ops/gen_function_schema.py from capi/tests/conformance.json and function_conformance.json; read here by a small
parser, `_load_cases`) for every served estimator and function: construction with the defaults, the generic refusal at
its stage, the unknown fit keyword, labels (numeric and text) through the core, a target axis, the fitted digest, the
device and numeric_mode rules.

One test per case: independent, no shared state (pytest -n <cores>)."""
import json
import math
import os
import types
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
_UNREPLAYED_RULES = {
    "VAR": "its fit takes neither X nor y (the runner passes the fixture's X)",
    "ExponentialSmoothing": "its fit takes neither X nor y (the runner passes the fixture's X)",
    "AutoARIMA": "its fit takes neither X nor y (the runner passes the fixture's X)",
    "GEE": "its fit takes neither X nor y (the runner passes the fixture's X)",
    "MixedLM": "its fit takes neither X nor y (the runner passes the fixture's X)",
    "MixedGLM": "its fit takes neither X nor y (the runner passes the fixture's X)",
    "UnobservedComponents": "its fit takes neither X nor y (the runner passes the fixture's X)",
    "STL": "its fit answers a DecomposeResult, the runner reads the fitted estimator",
    "WaveletPacket": "its constructor takes the data and fits (construct_input), the runner calls fit",
}
#: python_template.py `case_lines` (input_names "X"): a fit taking X column by column, its column count
_X_COLUMNS = {"NonlinearMixedEffects": 2}
_TRUE_WORDS, _FALSE_WORDS = {"true", "1", "yes"}, {"false", "0", "no"}
_NUMBER_WORDS = {"inf": math.inf, "+inf": math.inf, "-inf": -math.inf, "nan": math.nan}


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
    records, counts, schema_hash = {k: [] for k in "FESVX"}, {}, None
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
            value, _end = _value(tokens, 1)
            records.setdefault(tokens[0], []).append(value)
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
            "before_fit": e.get("before_fit"), "unknown_keyword": e.get("unknown_keyword"),
            "labels": bool(e.get("labels")), "targets": int(e.get("targets", 0)), "digest": bool(e.get("digest")),
            "device": ({"param": dev["param"], "stage": dev["stage"], "on_cpu": dev["on_cpu"]["text"],
                        "on_gpu": dev["on_gpu"]["text"]} if dev else None),
            "mode": {"param": md["param"], "stage": md["stage"], "on_fast": md["on_fast"]["text"]} if md else None,
            "fit_form": _FIT_FORM_WORDS.get(form, str(form)) if isinstance(form, int) else str(form),
            "gpu_only": bool(e.get("gpu_only")), "x_columns": _X_COLUMNS.get(e["name"], 0)}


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
            skipped.append((name, "LEFT: its fixture %s is not in conformance.json" % case["fixture"]))
            continue
        why = None
        if case["fit_form"] not in _RUNNER_FIT_FORMS:
            why = "its fit form %s (the runner replays %s)" % (case["fit_form"], ", ".join(_RUNNER_FIT_FORMS))
        else:
            why = _UNREPLAYED_RULES.get(name)
        if not why and case["before_fit"]:
            # python_template.py `runner_reason`: a before_fit the class does not offer (an X-less partial fit)
            key = name.encode("utf-8")
            if not any(s.estimator == key and s.op == rt.OP_PARTIAL_FIT and not s.inputs & rt._IN["X"]
                       for s in gen._METHODS):
                why = "its X-less partial fit before the fit, which the Python class does not offer"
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
                                 RECORDS={k: len(v) for k, v in records.items()}, COUNTS=counts)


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
        before_fit(model)
    return model.fit(X, y, **case_fit_keywords(case))


def before_fit(model):
    """The case's conformance_before_fit ("PARTIAL_FIT"): the class's X-less partial fit (AutoARIMA's search), run
    with no argument before its fit."""
    for s in slots_of(model._NAME):
        if s.op == rt.OP_PARTIAL_FIT and not s.inputs & rt._IN["X"]:
            return getattr(model, s.name.decode())()
    pytest.fail("%s offers no X-less partial fit (its case's before_fit)" % model._NAME)


CASE_OF = {c["estimator"]: c for c in C.CASES}


def case_fit_keywords(case):
    """The keywords EVERY fit of the case passes (schema conformance_fit "keywords": OrderedRMSE's permutation), as
    the user passes them."""
    return {k: value_of(v) for k, v in case.get("fit_keywords", ())} if case else {}


def fit_case(model, X, y, **kw):
    """The case's fit in its conformance form (lane W1C-GEN `fit_form`): xy, y_only (a fit without X: a label
    transformer, a forecaster), label_counts (X a column of ones), y_column (no X: the fixture's float y, one value a
    row: KaplanMeierFitter's durations), y_pairs (X and y rows x 2 of (class number, float y): a survival forest's
    (event, time)); with the case's fit keywords and, first, its X-less partial fit (conformance_before_fit:
    AutoARIMA's search), as capi/tests/capi_smoke.c `case_fit_call` does. A gpu_only estimator's fit on a CPU library is
    refused in the core's words (checked), and the case's later steps are skipped."""
    case = CASE_OF.get(model._NAME)
    form = case.get("fit_form", "xy") if case else "xy"
    kw = dict(case_fit_keywords(case), **kw)
    if case and case.get("gpu_only") and COLUMN["device"] == "cpu":
        refuses(lambda: model.fit(X, y, **kw) if y is not None else model.fit(X, **kw), "GPU")
        pytest.skip("gpu_only: %s's fit is refused on a CPU library (checked)" % model._NAME)
    if case and case.get("before_fit"):
        before_fit(model)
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
    xs = (X,)
    if case and case.get("x_columns"):
        # a fit taking X column by column (input_names: NonlinearMixedEffects.fit(ID, TIME, DV))
        xs = tuple(np.asarray(X)[:, j] for j in range(case["x_columns"]))
    return model.fit(*xs, **kw) if y is None else model.fit(*xs, y, **kw)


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
        assert model.classes_.tolist() == [0, 10]
        assert model.classes_.dtype == labels.dtype
        p = model.predict(X)
        assert p.dtype == labels.dtype
        assert set(np.unique(p).tolist()) <= {0, 10}
        if hasattr(model, "score"):
            assert model.score(X, labels) == pytest.approx(float(np.mean(p == labels)))
    # another numeric dtype is copied once into int64 and encoded by the core
    model = fit_on(case, X, codes.astype(np.int8))
    assert model.classes_.tolist() == [0, 1]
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


def function_of(path):
    obj = ml
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


_NP_DTYPES = {"F32": np.float32, "F64": np.float64, "I32": np.int32, "I64": np.int64, "U8": np.uint8,
              "U32": np.uint32, "I8": np.int8}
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
        return np.asarray(list(a["data"]))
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


def case_arrays(case, path):
    """The case's arrays as the function's arguments: a key given once its array; a key REPEATED, the items of an
    ARRAY LIST in order (a list); "<list>.<name>" an item of a named ARRAY LIST (a dict {name: array})."""
    lists = slot_of(path).lists
    out = {}
    for a in case.get("arrays", []):
        key = a["key"]
        head, dot, name = key.partition(".")
        if dot and lists.get(head) == "named":
            out.setdefault(head, {})[name] = case_array(a)
        elif lists.get(key) is not None:
            out.setdefault(key, []).append(case_array(a))
        else:
            out[key] = case_array(a)
    return out


def call_function(fn, path, kwargs):
    """The function called as the user calls it: an ARRAY LIST taken as *args (train_test_split(*arrays)) positional."""
    star = slot_of(path).star
    if star is not None and star in kwargs:
        rest = dict(kwargs)
        return fn(*rest.pop(star), **rest)
    return fn(**kwargs)


#: parity-api audit (2026-12-09): a case text naming a repository file or output directory ("src/..." or "build/...":
#: lm_corpus.prepare's corpus, rank file and cache in capi/tests/function_conformance.json) is relative to the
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
    if not isinstance(out, dict):
        return out
    if name in out:
        return out[name]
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


def same(got, want, tolerance):
    got = np.asarray(got)
    if np.iscomplexobj(got):
        # a complex output against its expectation's (re, im) parts, interleaved
        got = np.stack([got.real, got.imag], axis=-1)
    got = np.ravel(np.asarray(got, dtype=np.float64))
    want = np.asarray([float(x) for x in want], dtype=np.float64)
    if got.shape != want.shape:
        return False
    if tolerance == 0:
        return bool(np.array_equal(got, want, equal_nan=True))
    return bool(np.allclose(got, want, rtol=tolerance, atol=tolerance, equal_nan=True))


def slot_of(path):
    """The function's slot (its outputs' names, its JSON outputs)."""
    from mojolearn_capi import _generated_functions as gf
    return getattr(gf, "_F_" + "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in path))


def by_name(path, out):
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
    if hasattr(out, "_fields"):
        return {n: getattr(out, f) for n, f in zip(names, out._fields)}
    if isinstance(out, tuple):
        return dict(zip(names, out))
    return out if len(names) == 1 else {names[0]: out}


FUNCTION_CASES = [f for f in C.FUNCTION_CASES if not f.get("skip")]


@pytest.mark.parametrize("entry", FUNCTION_CASES, ids=[f["function"] for f in FUNCTION_CASES])
def test_function_cases(entry):
    fn = function_of(entry["function"])
    assert fn is not None, "%s is served by the core and not generated" % entry["function"]
    if entry.get("owes_case") or not entry.get("cases"):
        pytest.skip("the function's lane owes an inline case (capi/tests/function_conformance.json)")
    left = []
    for case in entry["cases"]:
        why = case_left(case)
        if why:
            # lane FIX-TEMPLATES: a case this runner cannot pass is LEFT with its reason (the R runner's rule: the
            # others replay, the test is then skipped with every reason)
            left.append("%s: %s" % (case.get("source") or "", why))
            continue
        path = entry["function"]
        kwargs = dict(case_arrays(case, path), **case_values(case))
        if case.get("refusal"):
            refuses(lambda: call_function(fn, path, kwargs), case["refusal"])
            continue
        out = by_name(path, call_function(fn, path, kwargs))
        # a process-state function (the entry's twice false: set_numeric_profile answers the default it replaces) is
        # called once; the second call was made for every function and changed the process for the later cases
        again = by_name(path, call_function(fn, path, kwargs)) if entry.get("twice") else None
        json_outputs = slot_of(path).json_outputs
        for expect in case.get("expect", []):
            if isinstance(out, dict) and set(out) <= set(slot_of(path).out_names):
                got = expected_of(out, expect["name"], path)
            elif isinstance(out, dict) and expect["name"] in out:
                got = out[expect["name"]]  # one output that is a named list's dict: its item by name
            else:
                got = out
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
            assert same(got, expect["values"], expect.get("tolerance", 0)), (path, expect["name"])
        if entry.get("twice") and json_outputs:
            assert again == out  # a JSON output's decoded value: the same value twice
        elif entry.get("twice"):
            if isinstance(out, dict):
                for k in out:
                    if out[k] is not None:
                        assert same(again[k], np.ravel(np.asarray(out[k], dtype=np.float64)).tolist(), 0)
            elif out is not None and not (isinstance(out, float) and math.isnan(out)):
                assert same(again, np.ravel(np.asarray(out, dtype=np.float64)).tolist(), 0)
    passable = [c for c in entry["cases"] if not case_left(c)]
    if passable:
        first = passable[0]
        kwargs = dict(case_arrays(first, entry["function"]), **case_values(first), bogus=True)
        refuses(lambda: call_function(fn, entry["function"], kwargs), entry["unknown_keyword"])
    if left:
        pytest.skip("LEFT: " + "; ".join(left))
