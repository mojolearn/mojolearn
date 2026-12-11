# SPDX-License-Identifier: Apache-2.0
"""EXTERNALLY EXPORTED ONNX MODELS THROUGH THE INSTALLED PUBLIC API (lane onnx-ext, 2026-12-11).

Andrew, 2026-12-11: "load one externally exported ONNX model through the installed public API and compare its
predictions with the original runtime. Include an input that exercises a known semantic difference, such as an unseen
LabelEncoder category."

The models were exported by skl2onnx and run by onnxruntime ONCE (tools/fixtures/onnx_external/generate.py, pinned
versions in tests/fixtures/onnx_external/PROVENANCE.json); this test reads only those committed files: it imports
neither onnx nor onnxruntime, computes no reference, and reaches Mojolearn only through the installed package's
public names (`mojolearn.load_model`, `mojolearn.model_format`, `mojolearn.column`, the loaded estimators' methods).

What each model must do, in the library's numeric mode (`mojolearn.column()["numeric_mode"]`; run the test once
with the identical library and once with the fast one, MOJOLEARN_LIB_NAME):

  rf.onnx              loads in both modes as RandomForestClassifier. Labels equal onnxruntime's exactly.
                       Probabilities within FOREST_ATOL: the leaves are the file's float32 words (4 trees, so the
                       file's p / 4 weights scale back exactly), but Mojolearn's forest sums its trees in its own
                       fixed order while onnxruntime adds them one by one: a last-bit difference of the sum is allowed.
                       "nan": refused in words (Mojolearn's forest admits no NaN X; onnxruntime routes it by the
                       file's missing-value tracks). "subnormal" and "threshold": equal to onnxruntime (labels exact).
  zero_threshold.onnx  identical: refused in words naming the subnormal band and `fast` (identical flushes a
                       subnormal input to zero before the compare, so it cannot split +subnormal from 0 as ONNX does).
                       fast: loads; its rows equal onnxruntime's; the +/- subnormal rows equal onnxruntime's on the CPU
                       column (a GPU column's fast arithmetic may flush them: then each is one of the two branches).
  logreg.onnx          loads in both modes as LogisticRegression (skl2onnx's default export, with its ZipMap).
                       Labels exact; probabilities within LOGREG_ATOL: the linear scores and the softmax are
                       Mojolearn's own float32 arithmetic (another summation order and exp than onnxruntime's).
  label_encoder.onnx   loads in both modes as LabelEncoder; transform equals onnxruntime's codes exactly, the
                       unseen labels included: they answer the file's default_int64, as ONNX does (an imported model
                       predicts what the file says; a LabelEncoder fitted by Mojolearn still refuses them).
  rf_pipeline.onnx     (audit onnx-ext) StandardScaler + RandomForestClassifier as skl2onnx writes it (a Scaler
                       feeding a TreeEnsembleClassifier): loads in both modes as RandomForestClassifier, the Scaler
                       folded exactly into the trees' float32 tests; rows and the fold's edge equal onnxruntime's
                       (labels exact, probabilities within FOREST_ATOL).

Fixtures absent: the tests FAIL under CI (CI=true) or MOJOLEARN_REQUIRE_ONNX_FIXTURES=1, and skip, saying how to make
them, in a development checkout.

    python3 -m pytest -q tests/api/test_onnx_external.py
"""
import hashlib
from importlib import metadata
import json
import os
import pathlib

import numpy as np
import pytest

REQUIRED = os.environ.get("CI", "").lower() in ("1", "true") or os.environ.get("MOJOLEARN_REQUIRE_ONNX_FIXTURES") == "1"
if REQUIRED:
    import mojolearn
else:
    mojolearn = pytest.importorskip("mojolearn")

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "onnx_external"
COLUMN = mojolearn.column()
MODE = COLUMN["numeric_mode"]
DEVICE = COLUMN["device"]
#: rf.onnx's probabilities: the sum of four float32 tree words in another order (module note)
FOREST_ATOL = 1e-6
#: logreg.onnx's probabilities: Mojolearn's float32 scores and softmax against onnxruntime's (module note)
LOGREG_ATOL = 1e-5


#: audit onnx-ext: absent fixtures FAIL where the run must cover them (CI: GitHub Actions sets CI=true on every
#: runner; a box run sets MOJOLEARN_REQUIRE_ONNX_FIXTURES=1) and SKIP, saying how to make them, in a development
#: checkout (the generator needs scikit-learn, skl2onnx and onnxruntime, which the product never installs)


def _doc(name):
    path = FIXTURES / name
    if not path.is_file():
        said = ("%s is missing: run python3 -I tools/fixtures/onnx_external/generate.py (its pinned versions) and "
                "commit tests/fixtures/onnx_external/" % path)
        if REQUIRED:
            pytest.fail(said)
        pytest.skip(said + " (a development checkout: CI and MOJOLEARN_REQUIRE_ONNX_FIXTURES=1 fail here instead)")
    return json.loads(path.read_text())


def _f32(block):
    words = np.array([int(h, 16) for h in block["f32_hex"]], dtype=np.uint32)
    return words.view(np.float32).reshape(block["shape"])


def _load(name):
    return mojolearn.load_model(str(FIXTURES / name))


def test_fixture_files_are_the_generated_ones():
    prov = _doc("PROVENANCE.json")
    models = ("rf", "zero_threshold", "logreg", "label_encoder", "rf_pipeline")
    assert set(prov["files"]) == {name + ext for name in models for ext in (".onnx", ".json")}
    if REQUIRED:
        assert prov["pinned"] and prov["packages"] == prov["pins"], prov["packages"]
        installed = metadata.distribution("mojolearn").locate_file("mojolearn/__init__.py")
        assert pathlib.Path(mojolearn.__file__).resolve() == installed.resolve()
    expected_mode = os.environ.get("MOJOLEARN_EXPECT_ONNX_MODE")
    if expected_mode:
        assert MODE == expected_mode, COLUMN
    for name, digest in prov["files"].items():
        assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == digest, name


def _same_classifier(model, case, atol):
    x = _f32(case["X"])
    want_labels = np.asarray(case["ort"]["label"], dtype=np.int64)
    want_proba = _f32(case["ort"]["probabilities"]).astype(np.float64)
    got_labels = np.asarray(model.predict(x)).astype(np.int64)
    got_proba = np.asarray(model.predict_proba(x), dtype=np.float64)
    assert np.array_equal(got_labels, want_labels), (got_labels.tolist(), want_labels.tolist())
    assert got_proba.shape == want_proba.shape
    assert np.allclose(got_proba, want_proba, rtol=0.0, atol=atol), np.abs(got_proba - want_proba).max()


def test_random_forest_equals_onnxruntime():
    doc = _doc("rf.json")
    assert mojolearn.model_format(str(FIXTURES / "rf.onnx")) == "onnx"
    model = _load("rf.onnx")
    assert type(model).__name__ == "RandomForestClassifier"
    assert np.array_equal(np.asarray(model.classes_).astype(np.int64), np.asarray(doc["classes"], dtype=np.int64))
    _same_classifier(model, doc["cases"]["rows"], FOREST_ATOL)


def test_random_forest_refuses_nan_where_onnxruntime_routes_it():
    doc = _doc("rf.json")
    model = _load("rf.onnx")
    x = _f32(doc["cases"]["nan"]["X"])
    assert np.isnan(x).any()
    # THE KNOWN DIFFERENCE (docs/evidence/onnx/README.md): onnxruntime routes a NaN by the file's
    # nodes_missing_value_tracks_true; Mojolearn's forest has no missing-value arm and refuses a non-finite X in its
    # admission's words (scikit-learn's "Input X contains NaN or infinity (<class>)."; the forest kernel's own "X
    # contains NaN or infinity; the forest has no missing-value arm"), for every forest, imported or fitted here
    with pytest.raises(ValueError, match=r"X contains NaN or infinity"):
        model.predict(x)
    with pytest.raises(ValueError, match=r"X contains NaN or infinity"):
        model.predict_proba(x)


def test_random_forest_subnormal_input_equals_onnxruntime():
    # every threshold of rf.onnx is a normal float32 (the generator's premise), so identical's flush of a subnormal
    # input to zero takes the branch onnxruntime takes
    case = _doc("rf.json")["cases"]["subnormal"]
    x = _f32(case["X"])
    assert np.any((x != 0) & (np.abs(x) < np.finfo(np.float32).tiny))
    _same_classifier(_load("rf.onnx"), case, FOREST_ATOL)


def test_random_forest_on_the_float32_threshold_equals_onnxruntime():
    # x equal to the file's float32 threshold goes left (BRANCH_LEQ) in onnxruntime and in Mojolearn; scikit-learn
    # tests its float64 threshold (case["threshold"]["rounds_up"] says whether it may answer otherwise)
    case = _doc("rf.json")["cases"]["threshold"]
    x = _f32(case["X"])
    t = np.array([int(case["threshold"]["onnx_f32_hex"], 16)], dtype=np.uint32).view(np.float32)[0]
    feature = case["threshold"]["feature"]
    assert x[0, feature] == t and x[1, feature] == np.nextafter(t, np.float32(np.inf))
    reference = _f32(case["ort"]["probabilities"])
    assert np.max(np.abs(reference[0] - reference[1])) > 2 * FOREST_ATOL
    _same_classifier(_load("rf.onnx"), case, FOREST_ATOL)


def test_zero_threshold_tree_identical_refuses_fast_loads():
    doc = _doc("zero_threshold.json")
    if MODE == "identical":
        with pytest.raises(ValueError, match="subnormal band") as refused:
            _load("zero_threshold.onnx")
        assert "fast" in str(refused.value)
        return
    model = _load("zero_threshold.onnx")
    _same_classifier(model, doc["cases"]["rows"], FOREST_ATOL)
    case = doc["cases"]["subnormal"]
    got = np.asarray(model.predict(_f32(case["X"]))).astype(np.int64).tolist()
    if DEVICE == "cpu":
        assert got == case["ort"]["label"]
    else:
        # a GPU column's fast arithmetic may flush a subnormal input: each row takes one of the split's two branches
        assert all(g in (0, 1) for g in got), got


def test_logistic_regression_equals_onnxruntime():
    doc = _doc("logreg.json")
    model = _load("logreg.onnx")
    assert type(model).__name__ == "LogisticRegression"
    _same_classifier(model, doc["cases"]["rows"], LOGREG_ATOL)


def test_label_encoder_answers_the_files_default_for_an_unseen_label():
    doc = _doc("label_encoder.json")
    case = doc["cases"]["labels"]
    assert case["unseen"], "the fixture has no unseen label"
    model = _load("label_encoder.onnx")
    assert type(model).__name__ == "LabelEncoder"
    assert [str(c) for c in np.asarray(model.classes_).tolist()] == doc["classes"]
    got = np.asarray(model.transform(case["y"])).astype(np.int64).tolist()
    assert got == case["ort"]["codes"]
    for i in case["unseen"]:
        assert got[i] == doc["default_int64"]


def test_label_encoder_fitted_here_still_refuses_an_unseen_label():
    case = _doc("label_encoder.json")["cases"]["labels"]
    fitted = mojolearn.LabelEncoder().fit(_doc("label_encoder.json")["classes"])
    with pytest.raises(ValueError, match="unseen"):
        fitted.transform(case["y"])


def test_scaler_and_forest_pipeline_equals_onnxruntime():
    # audit onnx-ext: the Scaler is folded exactly into the trees' float32 tests (core/onnx_ml_import.mojo, section "a
    # Scaler in front of a tree ensemble"): the loaded model is the forest of the whole pipeline. Labels exact,
    # probabilities as rf.onnx's (FOREST_ATOL: the same four float32 tree words summed in another order)
    doc = _doc("rf_pipeline.json")
    model = _load("rf_pipeline.onnx")
    assert type(model).__name__ == "RandomForestClassifier"
    assert np.array_equal(np.asarray(model.classes_).astype(np.int64), np.asarray(doc["classes"], dtype=np.int64))
    _same_classifier(model, doc["cases"]["rows"], FOREST_ATOL)
    # the fold's edge: the largest float32 x whose scaled value passes tree 0's root test, and the float32 just past
    # it, which onnxruntime sends to the other child: equal labels and probabilities
    edge = doc["cases"]["fold_edge"]
    reference = _f32(edge["ort"]["probabilities"])
    assert np.max(np.abs(reference[0] - reference[1])) > 2 * FOREST_ATOL
    _same_classifier(model, edge, FOREST_ATOL)
