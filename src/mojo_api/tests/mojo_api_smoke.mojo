# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER FROM A MOJO PROGRAM (lane MOJOAPI, 2026-12-05): the typed first slice of mojo_api/ on the
fixtures and expected values of core/tests/core_member_smoke.mojo (StandardScaler 8 x 3 against a float64
oracle; KMeans two groups of 6 rows, seed 7) and capi/tests/capi_smoke.c (LinearRegression y = 1 + 2 x0 - 3 x1;
Ridge alpha 1 without intercept: [7/8, 11/8]; RandomForestClassifier 10 trees split at x0 >= 10), plus the
refusals: a NaN in X refused in the Python door's words, a wrong column count, an unrouted family, an empty X.
No Python, no bindings/, nothing of the core compiled: the program links the built C library libmojolearn_core (lane
mojo-link-c, 2026-12-11), as every other language's tests do, and runs on that library's column. Build and run from
the repository root (src/mojo_api/LINKING.md; MOJOLEARN_LIB_DIR the library's directory, MOJOLEARN_LIB_NAME its name,
mojolearn_core for the CPU column, MOJOLEARN_RUNTIME_LIB_DIR the Mojo runtime's):

    pixi run mojo build -j 1 -I src -o build/mojo_api_smoke \
        -Xlinker -L$MOJOLEARN_LIB_DIR -Xlinker -l$MOJOLEARN_LIB_NAME \
        -Xlinker -rpath -Xlinker $MOJOLEARN_LIB_DIR -Xlinker -rpath -Xlinker $MOJOLEARN_RUNTIME_LIB_DIR \
        src/mojo_api/tests/mojo_api_smoke.mojo
    build/mojo_api_smoke

It runs every case and prints one line per case (PASS, or FAIL with the failed claim or the core's words), a count line,
then `mojo_api_smoke: PASS` and exits 0, or exits 1 when any case failed.
"""
from std.math import sqrt, nan
from std.sys import exit
from std.os import getenv
from std.collections import Optional
from mojo_api.member import (
    Member, apply_int32, apply_float32, f32_matrix, out_matrix, named_int, named_text, named_integers, named_texts,
    named_tuple_texts,
)
from mojo_api.functions import DigestOf, FunctionOutputs, digest
# lane forms-b: explicit folds, the named-value list, the pinned float32 state value
from mojo_api.member import FoldPairs, Value, lend_f32
# lane forms-c: THE TABLE X and the notice categories
from mojo_api.member import Table, notice_category_name
# wave 32: the estimator-valued parameter form (a Pipeline of steps)
from mojo_api.member import EstimatorList
# wave 33: an estimator leaf in a tree value (ColumnTransformer) and a search's grid
from mojo_api.member import TreeValue
from std.memory import ArcPointer
# lane mojo-link-c: the header's words (mojo_api/capi_extern.mojo), the adapter's values and the linked library's column
# and schema (were core/member_families.mojo, core/admission_table.mojo, core/member_abi.mojo,
# core/member_schema_types.mojo, core/member_schema_table.mojo SCHEMA_HASH and core/member_route_rule.mojo's compiled
# MEMBER_ROUTE_MODE: the column is the linked library's, read at run time)
from mojo_api.capi_extern import (
    MEMBER_FAMILY_SEARCH, TABLE_X, TABLE_COLUMN_WORDS, TABLE_COLUMN_NUMBERS, TABLE_COLUMN_CELLS, TABLE_COLUMN_CODES,
    MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_F32, MODE_FAST, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT,
    SCHEMA_VALUE_TEXT, TREE_LIST, mojolearn_core_schema_hash, DEVICE_CPU, VENDOR_METAL,
)
from mojo_api.verify_generated import verify, verify_coverage  # wave2 w2-mojo: verify_case
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_pack import core_column
from mojo_api.estimators_generated import (
    StandardScaler, MinMaxScaler, KMeans, LinearRegression, Ridge, RandomForestClassifier, MOJO_API_SCHEMA_HASH,
    LinearDiscriminantAnalysis, SGD, ConstantLR,
    ARIMA, STL, DecomposeResult,  # lane mojo-fit-result: a fit that returns Python's result object
    LabelEncoder,  # audit mojo-fit-result: a fit whose one array is y
    Pipeline,  # wave 32: steps given as an EstimatorList
    ColumnTransformer, GridSearchCV,  # wave 33: a TreeValue's estimator leaf; a search over a Pipeline
)
# lane adapters-thin Layer 3: THE ONE CASE FILE (src/capi/tests/conformance.cases), its function and split cases
# replayed by mojo_api/tests/conformance_runner.mojo (the generated function_conformance_generated.mojo and
# run_split_conformance are gone)
from mojo_api.tests.conformance_runner import run_conformance_cases

comptime _N = 8
comptime _D = 3
comptime _GROUP = 6


def _require(ok: Bool, message: String) raises:
    if not ok:
        raise Error("mojo_api_smoke: " + message)


def _refusal_of_predict(mut model: LinearRegression, x: List[Float32], rows: Int, cols: Int) -> String:
    """The refusal text of a predict that must be refused ("" when it was not)."""
    try:
        _ = model.predict(x, rows, cols)
    except error:
        return String(error)
    return String("")


# ---- StandardScaler (core_member_smoke `scaler_case`)


def scaler_case() raises:
    var x = List[Float32](length=_N * _D, fill=0.0)
    for i in range(_N):  # small-loop(fixture rows)
        x[i * _D] = Float32(i) * Float32(0.5)
        x[i * _D + 1] = Float32((i * 3) % 5) - Float32(2.0)
        x[i * _D + 2] = Float32(10.0) + Float32((i % 2) * 4)
    var scaler = StandardScaler()
    scaler.fit(x, _N, _D)
    var dst = scaler.transform(x, _N, _D)
    _require(len(dst) == _N * _D, "StandardScaler transform size " + String(len(dst)))
    var means = scaler.mean_()
    for j in range(_D):  # small-loop(oracle columns)
        var mean = 0.0
        for i in range(_N):  # small-loop(oracle rows)
            mean += Float64(x[i * _D + j])
        mean /= Float64(_N)
        var var_ = 0.0
        for i in range(_N):  # small-loop(oracle rows)
            var t = Float64(x[i * _D + j]) - mean
            var_ += t * t
        var std = sqrt(var_ / Float64(_N))
        _require(abs(Float64(means[j]) - mean) <= 1e-5 + 1e-5 * abs(mean), "StandardScaler mean_[" + String(j) + "]")
        for i in range(_N):  # small-loop(oracle rows)
            var want = (Float64(x[i * _D + j]) - mean) / std
            var got = Float64(dst[i * _D + j])
            _require(abs(got - want) <= 1e-5 + 1e-5 * abs(want),
                     "StandardScaler transform [" + String(i) + "," + String(j) + "] " + String(got)
                     + " expected " + String(want))
    # a wrong column count is refused by the member, in its words
    var refused = False
    try:
        var short = List[Float32](length=_N * (_D - 1), fill=0.0)
        _ = scaler.transform(short, _N, _D - 1)
    except error:
        refused = String(error).byte_length() > 0
    _require(refused, "StandardScaler transform with 2 columns after a 3-column fit was not refused")


# ---- KMeans (core_member_smoke `kmeans_case`)


def kmeans_case() raises:
    var rows = 2 * _GROUP
    var x = List[Float32](length=rows * _D, fill=0.0)
    for g in range(2):  # small-loop(fixture groups)
        for i in range(_GROUP):  # small-loop(fixture rows)
            for j in range(_D):  # small-loop(fixture columns)
                x[(g * _GROUP + i) * _D + j] = Float32(g * 10) + Float32(((i + j) % 3) - 1) * Float32(0.25)
    var model = KMeans(n_clusters=2, random_state=7)
    var labels = model.fit_predict(x, rows, _D)
    var first = labels[0]
    var second = labels[_GROUP]
    _require(first != second and (first == 0 or first == 1) and (second == 0 or second == 1),
             "KMeans fit labels of the two groups: " + String(first) + ", " + String(second))
    for i in range(rows):  # small-loop(fixture rows)
        _require(labels[i] == (first if i < _GROUP else second), "KMeans fit label of row " + String(i))
    var query: List[Float32] = [9.5, 10.25, 10.0, 0.25, -0.5, 0.0]
    var predicted = model.predict(query, 2, _D)
    _require(predicted[0] == second and predicted[1] == first,
             "KMeans predict: " + String(predicted[0]) + ", " + String(predicted[1]))
    var centers = model.cluster_centers_()
    _require(len(centers) == 2 * _D, "KMeans centers size " + String(len(centers)))
    _require(model.n_features_in_() == _D, "KMeans n_features_in_ " + String(model.n_features_in_()))
    for g in range(2):  # small-loop(oracle groups)
        var label = Int(first if g == 0 else second)
        for j in range(_D):  # small-loop(oracle columns)
            var mean = 0.0
            for i in range(_GROUP):  # small-loop(oracle rows)
                mean += Float64(x[(g * _GROUP + i) * _D + j])
            mean /= Float64(_GROUP)
            var got = Float64(centers[label * _D + j])
            _require(abs(got - mean) <= 1e-5, "KMeans center " + String(label) + " column " + String(j)
                     + ": " + String(got) + " expected " + String(mean))
    # ownership: a moved model keeps working and is freed once, by its last owner
    var moved = model^
    var again = moved.predict(query, 2, _D)
    _require(again[0] == predicted[0] and again[1] == predicted[1], "KMeans predict after a move")


# ---- LinearRegression and Ridge (capi_smoke `linear_case`)


def linear_case() raises:
    var x: List[Float32] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 3.0]
    var y = List[Float32](length=6, fill=0.0)
    for i in range(6):  # small-loop(fixture rows)
        y[i] = Float32(1.0) + Float32(2.0) * x[i * 2] - Float32(3.0) * x[i * 2 + 1]
    var model = LinearRegression()
    model.fit(x, y, 6, 2)
    var query: List[Float32] = [2.0, 2.0, 3.0, 0.0]
    var got = model.predict(query, 2, 2)
    _require(abs(Float64(got[0]) + 1.0) <= 1e-4 and abs(Float64(got[1]) - 7.0) <= 1e-4,
             "LinearRegression predict " + String(got[0]) + ", " + String(got[1]) + " (expected -1, 7)")
    var coef = model.coef_()
    _require(len(coef) == 2 and abs(Float64(coef[0]) - 2.0) <= 1e-4 and abs(Float64(coef[1]) + 3.0) <= 1e-4,
             "LinearRegression coef_ (expected [2, -3])")
    _require(abs(model.intercept_() - 1.0) <= 1e-4, "LinearRegression intercept_ " + String(model.intercept_()))
    # THE ADMISSION: a NaN in X is refused in the Python door's words
    var bad: List[Float32] = [1.0, nan[DType.float32](), 0.0, 1.0]
    var text = _refusal_of_predict(model, bad, 2, 2)
    _require(text.find("Input X contains NaN or infinity (LinearRegression).") >= 0, "NaN refusal text: " + text)
    # an argument error of the adapter itself: 3 values for a 2 x 2 X
    var short: List[Float32] = [1.0, 2.0, 3.0]
    text = _refusal_of_predict(model, short, 2, 2)
    _require(text.find("ValueError: mojolearn Mojo API: X holds 3 values") >= 0, "short X refusal text: " + text)
    # an empty X: the Python door's empty-rows refusal (core/admitted_rows_plan.mojo)
    var empty = List[Float32]()
    text = _refusal_of_predict(model, empty, 0, 2)
    _require(text.byte_length() > 0, "an empty X was not refused")

    var rx: List[Float32] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var ry: List[Float32] = [1.0, 2.0, 3.0]
    var ridge = Ridge(alpha=1.0, fit_intercept=False)
    ridge.fit(rx, ry, 3, 2)
    var rq: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var rgot = ridge.predict(rq, 2, 2)
    _require(abs(Float64(rgot[0]) - 0.875) <= 1e-5 and abs(Float64(rgot[1]) - 1.375) <= 1e-5,
             "Ridge predict " + String(rgot[0]) + ", " + String(rgot[1]) + " (expected 0.875, 1.375)")


def pipeline_case() raises:
    """(wave 32) THE ESTIMATOR-VALUED PARAMETER: Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])
    made from Mojo (EstimatorList, Value.estimators), fitted on y = 2 x + 1 at x = 0 .. 3 and asked x = 4: the scaled
    fit is exact, so the answer is 9 by hand. An unnamed list item beside named ones is refused by the core."""
    var scale = StandardScaler()
    var lr = LinearRegression()
    var steps = EstimatorList()
    steps.add_named(String("scale"), scale.core_words())
    steps.add_named(String("lr"), lr.core_words())
    var pipe = Pipeline(Value.estimators(steps))
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var y: List[Float64] = [1.0, 3.0, 5.0, 7.0]
    pipe.fit(x, y, 4, 1)
    var query: List[Float32] = [4.0]
    var got = pipe.predict(query, 1, 1)
    _require(len(got) == 1 and abs(Float64(got[0]) - 9.0) <= 1e-4,
             "Pipeline(StandardScaler, LinearRegression) predict at 4: " + String(got[0]) + " (expected 9)")
    var mixed = EstimatorList()
    mixed.add_named(String("scale"), scale.core_words())
    mixed.add(lr.core_words())
    var refused = False
    try:
        var bad = Pipeline(Value.estimators(mixed))
        bad.fit(x, y, 4, 1)
    except:
        refused = True
    # (the lists hold handles only: the models stay alive past every construction that reads them, AGENTS.md part 6)
    _ = scale.core_words()
    _ = lr.core_words()
    _require(refused, "a Pipeline naming some steps but not all was not refused")


def column_transformer_case() raises:
    """(wave 33) AN ESTIMATOR LEAF IN A TREE VALUE: ColumnTransformer([("s", StandardScaler(), [0]),
    ("p", "passthrough", [1])]) made from Mojo (TreeValue.estimator, Value.tree) over X = (1, 10), (2, 20), (3, 30).
    By hand: column 0 has mean 2 and population variance 2/3, so it becomes -sqrt(1.5), 0, sqrt(1.5); column 1 passes
    through as 10, 20, 30; the output is 3 x 2, row-major."""
    var scale = StandardScaler()
    var t = TreeValue()
    t.list(2)
    t.tuple(3)
    t.text_value(String("s"))
    t.estimator(scale.core_words())
    t.list(1)
    t.integer(0)
    t.tuple(3)
    t.text_value(String("p"))
    t.text_value(String("passthrough"))
    t.list(1)
    t.integer(1)
    var ct = ColumnTransformer(Value.tree(t))
    var x: List[Float32] = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]
    var y: List[Float32] = [0.0, 0.0, 0.0]
    ct.fit(x, y, 3, 2)
    var got = ct.transform(x, 3, 2)
    var r: Float64 = 1.224744871391589  # sqrt(1.5): (x - mean) / population std of [1, 2, 3], written out
    var want: List[Float64] = [-r, 10.0, 0.0, 20.0, r, 30.0]
    _require(len(got) == 6, "ColumnTransformer transform size " + String(len(got)) + " (expected 6)")
    for k in range(6):  # small-loop(the 3 x 2 answer)
        _require(abs(got[k] - want[k]) <= 1e-5 + 1e-5 * abs(want[k]),
                 "ColumnTransformer transform [" + String(k // 2) + "," + String(k % 2) + "] " + String(got[k])
                 + " expected " + String(want[k]))
    # (the tree holds the scaler's handle only: the scaler stays alive past the construction and the fit, AGENTS.md
    # part 6)
    _ = scale.core_words()


def nested_search_case() raises:
    """(wave 33) A SEARCH OVER A NESTED ESTIMATOR: GridSearchCV(Pipeline([("scale", StandardScaler()),
    ("lr", LinearRegression())]), {"lr__fit_intercept": [True, False]}, cv=3) on y = 2 x + 1 at x = 0 .. 5. By hand:
    with an intercept every fold is fitted exactly (score 1); without one the scaled x has mean 0 on the training rows,
    so the fit misses the offset of 1 + 2 * mean(x) and scores below 1. The best candidate is fit_intercept=True, refit on
    all rows, and predicts 9 at x = 4."""
    var scale = StandardScaler()
    var lr = LinearRegression()
    var steps = EstimatorList()
    steps.add_named(String("scale"), scale.core_words())
    steps.add_named(String("lr"), lr.core_words())
    var pipe = Pipeline(Value.estimators(steps))
    var grid = TreeValue()
    grid.dict(1)
    grid.text_value(String("lr__fit_intercept"))
    grid.list(2)
    grid.boolean(True)
    grid.boolean(False)
    var search = GridSearchCV(Value.estimator(pipe.core_words()), Value.tree(grid), cv=Value.integer(3))
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float64] = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
    search.fit(x, y, 6, 1)
    var query: List[Float32] = [4.0]
    var got = search.predict(query, 1, 1)
    _require(len(got) == 1 and abs(Float64(got[0]) - 9.0) <= 1e-4,
             "GridSearchCV(Pipeline) predict at 4: " + String(got[0]) + " (expected 9)")
    # (the search and the pipeline hold handles only: every model stays alive past the fit and the predict)
    _ = pipe.core_words()
    _ = scale.core_words()
    _ = lr.core_words()


# ---- RandomForestClassifier (capi_smoke `forest_case`)


def forest_case() raises:
    var n = 20
    var x = List[Float32](length=n * 2, fill=0.0)
    var y = List[Int32](length=n, fill=0)
    for i in range(n):  # small-loop(fixture rows)
        x[i * 2] = Float32(i)
        x[i * 2 + 1] = Float32((i * 7) % 5)
        y[i] = Int32(1) if i >= 10 else Int32(0)
    var model = RandomForestClassifier(n_estimators=10)
    model.fit(x, y, n, 2, 2)
    var query: List[Float32] = [1.0, 2.0, 18.0, 2.0]
    var got = model.predict(query, 2, 2)
    _require(got[0] == 0 and got[1] == 1, "RandomForest predict " + String(got[0]) + ", " + String(got[1]))
    var proba = model.predict_proba(query, 2, 2)
    _require(len(proba) == 4, "RandomForest predict_proba size " + String(len(proba)))
    var shape = model.member.shape()
    _require(shape[0] == 2 and shape[2] == 2, "RandomForest shape features " + String(shape[0]) + " classes "
             + String(shape[2]))


# ---- ABI 6 (lane CORE-ADMIT): numeric labels in core, a fit keyword, a multi-target Ridge


def core_admit_case() raises:
    var n = 20
    var x = List[Float32](length=n * 2, fill=0.0)
    var labels = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        x[i * 2] = Float32(i)
        x[i * 2 + 1] = Float32((i * 7) % 5)
        labels[i] = 20.0 if i >= 10 else 10.0
    var model = RandomForestClassifier(n_estimators=10)
    model.fit(x, labels, n, 2, feature_importances=True)
    var query: List[Float32] = [1.0, 2.0, 18.0, 2.0]
    var got = model.predict_labels(query, 2, 2)
    _require(got[0] == 10.0 and got[1] == 20.0, "labelled predict " + String(got[0]) + ", " + String(got[1]))
    var classes = model.classes_()
    _require(len(classes) == 2 and classes[0] == 10.0 and classes[1] == 20.0, "classes_ of a labelled fit")
    # score is the accuracy of the model's own predict on the same rows (scikit-learn ClassifierMixin.score); a
    # bootstrapped 10-tree forest need not fit every training row, so the expected value is counted, never assumed 1
    # (the C smoke's first ABI 6 run scored 0.95 on this fixture).
    var fitted = model.predict_labels(x, n, 2)
    var hits = 0
    for i in range(n):  # small-loop(fixture rows)
        _require(fitted[i] == 10.0 or fitted[i] == 20.0, "labelled predict on the fit rows " + String(fitted[i]))
        if fitted[i] == labels[i]:
            hits += 1
    var score = model.score(x, labels, n, 2)
    _require(score == Float64(hits) / Float64(n) and hits >= n - 2,
             "labelled score " + String(score) + " (predict matches " + String(hits) + " of " + String(n) + ")")
    var importances = model.feature_importances_()
    _require(len(importances) == 2 and abs(Float64(importances[0] + importances[1]) - 1.0) <= 1e-4,
             "feature_importances_ of fit(feature_importances=True)")
    # a multi-target Ridge: predict is rows x 2 (its OUTPUTS width), intercept_ one per target
    var rx: List[Float32] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0]
    var ry: List[Float32] = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0]
    var ridge = Ridge()
    ridge.fit(rx, ry, 4, 2, targets=2)
    var rq: List[Float32] = [1.0, 0.0]
    var rp = ridge.predict(rq, 1, 2)
    _require(len(rp) == 2 and abs(Float64(rp[1]) - 10.0 * Float64(rp[0])) <= 1e-3 * abs(Float64(rp[1])),
             "multi-target Ridge predict width " + String(len(rp)))
    var intercepts = ridge.intercept_()
    _require(len(intercepts) == 2, "multi-target Ridge intercept_ holds " + String(len(intercepts)) + " values")


# ---- ABI 9 amended (lane A2-R): TEXT labels, sizing by the core, the function conformance replay


def text_labels_case() raises:
    """Text labels go to the core as one packed TEXT buffer: classes_ in code point order (Python's sort of str: "B"
    before "a"), predict returns the labels through the class index, score takes the text labels; a later fit on
    numbers forgets the text classes."""
    var n = 12
    var x = List[Float32](length=n * 2, fill=0.0)
    var y = List[String]()
    for i in range(n):  # small-loop(fixture rows)
        x[i * 2] = Float32(i % 3) * Float32(10.0)
        x[i * 2 + 1] = Float32(i % 2)
        y.append(String("b") if i % 3 == 0 else (String("B") if i % 3 == 1 else String("a")))
    var model = RandomForestClassifier(n_estimators=10, random_state=3)
    model.fit(x, y, n, 2)
    var classes = model.classes_text()
    _require(len(classes) == 3 and classes[0] == "B" and classes[1] == "a" and classes[2] == "b",
             "classes_ of a fit on text labels, in code point order")
    var got = model.predict_text(x, n, 2)
    var hits = 0
    for i in range(n):  # small-loop(fixture rows)
        _require(got[i] == "B" or got[i] == "a" or got[i] == "b", "text predict row " + String(i) + ": " + got[i])
        if got[i] == y[i]:
            hits += 1
    var score = model.score(x, y, n, 2)
    _require(score == Float64(hits) / Float64(n), "text score " + String(score) + " (predict matches " + String(hits)
             + " of " + String(n) + ")")
    var proba = model.predict_proba(x, n, 2)
    _require(len(proba) == n * 3, "predict_proba of a text fit: one column per class, " + String(len(proba)))
    # UTF-8 labels: "é" (bytes C3 A9) sorts after "z"
    var u = List[String]()
    for i in range(n):  # small-loop(fixture rows)
        u.append(String("z") if i % 2 == 0 else String("é"))
    var other = RandomForestClassifier(n_estimators=5, random_state=3)
    other.fit(x, u, n, 2)
    var uc = other.classes_text()
    _require(len(uc) == 2 and uc[0] == "z" and uc[1] == "é", "classes_ of UTF-8 text labels")
    # a fit on numeric labels forgets the text classes; predict_text is then refused in words (adapters3: the core's
    # presented form of the output is numeric, so no labels field is answered)
    var labels = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        labels[i] = Float64(i % 2)
    model.fit(x, labels, n, 2)
    var refused = False
    try:
        _ = model.predict_text(x, n, 2)
    except error:
        refused = String(error).byte_length() > 0
    _require(refused, "predict_text after a numeric fit was not refused")
    # a label holding a NUL byte cannot be passed (the core reads a value up to its NUL): refused in the packing copy
    # (lane AUDIT-A2-R)
    var nul = u.copy()
    nul[1] = String("a") + chr(0) + String("b")
    var nul_refused = String("")
    try:
        var third = RandomForestClassifier(n_estimators=5, random_state=3)
        third.fit(x, nul, n, 2)
    except error:
        nul_refused = String(error)
    _require(nul_refused.find("holds a NUL byte") >= 0, "a NUL in a text label was not refused: " + nul_refused)


def stl_case() raises:
    """Lane mojo-fit-result (core-forms B2; Andrew, 2026-12-11): STL.fit returns Python's DecomposeResult, typed,
    built from the fit's own RESULT. A caller that ignores the return (the fit as a statement) compiles and reads the
    fitted-state accessors, which stay; a caller that keeps it reads trend / seasonal / resid from the struct. The
    series is member_cases_core_forms.json's `core_forms_stl_result_object` (whole numbers: observed exact)."""
    var series: List[Float64] = [1.0, 3.0, 2.0, 5.0, 2.0, 4.0, 3.0, 6.0, 3.0, 5.0, 4.0, 7.0]
    # the existing caller: the return ignored, the components read through the accessors. Discarded as `_ =`, the
    # tree's form for a dropped owning result (conformance_runner.mojo `_ = m.call_result(...)`, the parity suites'
    # `_ = m.member.call_named(...)`); no compiled precedent here of a bare call statement dropping a heap-owning struct
    # (bpe_train.mojo's `heap.pop()` returns nothing), so the form with precedent (audit mojo-fit-result)
    var plain = STL(series, 0, period=Optional[Int](4))
    _ = plain.fit()
    var trend = plain.trend()
    var seasonal = plain.seasonal()
    var resid = plain.resid()
    _require(len(trend) == 12 and len(seasonal) == 12 and len(resid) == 12,
             "STL accessors after a fit whose return is ignored: 12 values each, got " + String(len(trend)))
    # the new caller: the fit's typed return
    var model = STL(series, 0, period=Optional[Int](4))
    var result: DecomposeResult = model.fit()
    _require(len(result.observed) == 12 and len(result.trend) == 12 and len(result.seasonal) == 12
             and len(result.resid) == 12 and len(result.weights) == 12,
             "STL.fit's DecomposeResult: 12 values per field, got " + String(len(result.trend)))
    for i in range(12):  # small-loop(the 12-point series)
        _require(result.observed[i] == series[i], "DecomposeResult.observed[" + String(i) + "] is the series")
        # an equal fit of the same source: the same values, by the return and by the accessors
        _require(result.trend[i] == Float64(trend[i]) and result.seasonal[i] == Float64(seasonal[i])
                 and result.resid[i] == Float64(resid[i]),
                 "DecomposeResult and the accessors of an equal fit differ at " + String(i))
        _require(abs(result.observed[i] - result.trend[i] - result.seasonal[i] - result.resid[i]) <= 1e-4,
                 "observed = trend + seasonal + resid at " + String(i))
    # the accessors of the fit that returned it read the same state
    var after = model.trend()
    _require(len(after) == 12 and Float64(after[11]) == result.trend[11], "STL.trend() after the returning fit")


def arima_forecast_case() raises:
    """The fitted model's three future steps equal predict's half-open range in both series."""
    var series = List[Float32]()
    for s in range(2):
        for t in range(30):
            series.append(Float32(s + 1) + Float32(t % 7) * 0.25 + Float32(t) * 0.05)
    var model = ARIMA()
    model.fit(series, 2, 30)
    var forecast = model.forecast(3)
    var predicted = model.predict(start=Optional[Int](30), end=Optional[Int](33))
    var name = forecast.name_at(0)
    var shape = forecast.shape_of(name)
    _require(len(shape) == 2 and shape[0] == 2 and shape[1] == 3, "ARIMA forecast shape")
    var points = forecast.f64(name)
    var span = predicted.f64(predicted.name_at(0))
    _require(len(points) == 6 and len(span) == 6, "ARIMA forecast and prediction lengths")
    for i in range(6):
        _require(points[i] == span[i], "ARIMA forecast differs from the future prediction range")

    var unexpected: List[Float32] = [1, 2, 3, 4, 5, 6]
    var refused = String("")
    try:
        _ = model.forecast(3, Optional[List[Float32]](unexpected^))
    except error:
        refused = String(error)
    _require(refused.find("the model was fit without any regression") >= 0, "ARIMA must pass future regressors to the fitted model: " + refused)

    # (cxa-mojo-link: exog is float32 at fit as at forecast / predict, the schema's dtype; was List[Float64] at fit)
    var past = List[Float32]()
    for i in range(60):  # small-loop(fixture rows)
        past.append(Float32(i % 5))
        past.append(Float32(i % 3))
    var regression = ARIMA()
    regression.fit(series, 2, 30, exog=Optional[List[Float32]](past^), exog_cols=2)
    var future: List[Float32] = [1, 0, 2, 1, 3, 2, 4, 1, 0, 0, 1, 2]
    var with_exog = regression.forecast(3, Optional[List[Float32]](future^), exog_cols=2)
    var dims = with_exog.shape_of(with_exog.name_at(0))
    _require(len(dims) == 2 and dims[0] == 2 and dims[1] == 3, "ARIMA forecast with two regressors")



def y_only_fit_case() raises:
    """Audit mojo-fit-result (coordinator, 2026-12-11): a fit whose one array is y, Python's LabelEncoder.fit(y), in
    its numeric-labels and TEXT forms (was LEFT "a method without X"): the one Member fit with no X; classes_ the
    sorted distinct labels."""
    var labels: List[Float64] = [3.0, 1.0, 3.0, 2.0]
    var numeric = LabelEncoder()
    numeric.fit(labels)
    var classes = numeric.classes_()
    _require(len(classes) == 3 and classes[0] == 1.0 and classes[1] == 2.0 and classes[2] == 3.0,
             "LabelEncoder.fit(y) of numeric labels: classes_ is [1, 2, 3], got " + String(len(classes)) + " values")
    var texts: List[String] = ["b", "a", "b"]
    var text = LabelEncoder()
    text.fit(texts)
    # (a fitted attribute: the unfitted state refuses it)
    _require(text.numeric_mode_().byte_length() > 0, "LabelEncoder.fit(y) of TEXT labels: the fit's numeric_mode_ is read")


def sizing_case() raises:
    """THE TWO-CALL PROTOCOL: a query method sized by its schema rule (predict_log_proba as predict_proba), and a fit
    output sized by asking the unfitted state (KMeans' fit_transform: n_clusters columns; was not offered: the
    template guessed widths from X's columns only)."""
    var n = 12
    var x = List[Float32](length=n * 2, fill=0.0)
    var y = List[Int32](length=n, fill=0)
    for i in range(n):  # small-loop(fixture rows)
        x[i * 2] = Float32(i % 3) * Float32(10.0) + Float32(i) * Float32(0.1)
        x[i * 2 + 1] = Float32(i % 2)
        y[i] = Int32(i % 3)
    var km = KMeans(n_clusters=3, random_state=7)
    var distances = km.fit_transform(x, n, 2)
    _require(len(distances) == n * 3, "KMeans fit_transform: n_clusters columns, " + String(len(distances)))
    for i in range(len(distances)):  # small-loop(fixture outputs)
        _require(distances[i] >= 0.0, "KMeans fit_transform distance " + String(i))
    var lda = LinearDiscriminantAnalysis()
    lda.fit(x, y, n, 2, 3)
    var proba = lda.predict_proba(x, n, 2)
    var log_proba = lda.predict_log_proba(x, n, 2)
    _require(len(proba) == n * 3 and len(log_proba) == len(proba),
             "predict_log_proba sized as predict_proba: " + String(len(log_proba)) + " of " + String(len(proba)))


def function_case() raises:
    """The one case file's function cases (kind X) and split cases (kind S), replayed through the Mojo function call
    (mojo_api/functions.mojo) and Member's list form (mojo_api/tests/conformance_runner.mojo); the file's function
    schema must be the core's."""
    var replayed = run_conformance_cases(mojolearn_core_schema_hash())
    print("mojo_api_smoke: conformance cases replayed: " + String(replayed))


def unrouted_case() raises:
    """A family the core resolver does not route is refused at NEW in its words."""
    var words: List[Float64] = [0.0]
    var text = String("")
    try:
        # Search (40): a reserved family with no member, so no route on any column (core/member_route_resolve.mojo
        # MEMBER_ROUTE_FAMILIES lists every routed one; lane mojo-runner-fix: Fft (61), used here before, is routed
        # since its spherical-transform member landed: the case got that member's NEW-word refusal; Ensemble (39)
        # before it since ABI 9)
        var member = Member(MEMBER_FAMILY_SEARCH, words)
        _ = member.handle
    except error:
        text = String(error)
    _require(text.find("has no route in this library") >= 0, "unrouted family refusal text: " + text)


def named_case() raises:
    """The generated structs are made BY NAME (lane ADAPTER-GEN): the schema they came from is the core's; a fit
    stage refusal arrives at fit with the core's text (Python's timing), an int above 2**53 is refused, never
    rounded."""
    var library_schema = mojolearn_core_schema_hash()  # the linked library's (was the core's, compiled in)
    _require(MOJO_API_SCHEMA_HASH == library_schema, "generated from schema " + String(MOJO_API_SCHEMA_HASH)
             + ", linked library built from " + String(library_schema))
    var x = List[Float32](length=12 * _D, fill=1.0)
    var model = KMeans(n_clusters=0)
    var text = String("")
    try:
        _ = model.fit_predict(x, 12, _D)
    except error:
        text = String(error)
    _require(text == "ValueError: n_clusters must be at least 1, got 0", "KMeans(n_clusters=0).fit: " + text)
    var big = KMeans(n_clusters=9007199254740993)
    text = String("")
    try:
        _ = big.fit_predict(x, 12, _D)
    except error:
        text = String(error)
    _require(text.find("n_clusters=9007199254740993 is not exactly representable") >= 0,
             "KMeans(n_clusters=2**53+1).fit: " + text)


def minmax_case() raises:
    """MinMaxScaler, generated like the rest (lane AUDIT-GEN): feature_range is a tuple value (the core's
    SCHEMA_VALUE_NUMBERS), checked at fit with the Python door's words."""
    var x: List[Float32] = [0.0, 10.0, 1.0, 20.0, 2.0, 30.0, 3.0, 40.0]
    var range23: Tuple[Float64, Float64] = (2.0, 3.0)
    var scaler = MinMaxScaler(feature_range=Optional[Tuple[Float64, Float64]](range23^))
    scaler.fit(x, 4, 2)
    var z = scaler.transform(x, 4, 2)
    _require(abs(Float64(z[0]) - 2.0) <= 1e-6 and abs(Float64(z[7]) - 3.0) <= 1e-6,
             "MinMaxScaler(feature_range=(2, 3)).transform: " + String(z[0]) + " .. " + String(z[7]))
    var maxes = scaler.data_max_()
    _require(len(maxes) == 2 and maxes[1] == Float32(40.0), "MinMaxScaler.data_max_")
    var plain = MinMaxScaler()
    plain.fit(x, 4, 2)
    var unit = plain.transform(x, 4, 2)
    _require(abs(Float64(unit[0])) <= 1e-6 and abs(Float64(unit[7]) - 1.0) <= 1e-6, "MinMaxScaler() default range")
    var range11: Tuple[Float64, Float64] = (1.0, 1.0)
    var bad = MinMaxScaler(feature_range=Optional[Tuple[Float64, Float64]](range11^))
    var text = String("")
    try:
        bad.fit(x, 4, 2)
    except error:
        text = String(error)
    # (the core's words with their class, as every language receives them: the member case
    # proof.minmax_range_not_increasing; lane mojo-runner-fix: the case wanted the unclassed text)
    _require(text == "ValueError: feature_range must have lower < upper after Float32 conversion",
             "MinMaxScaler(feature_range=(1, 1)).fit: " + text)


def digest_case() raises:
    """ABI 7 (lane CAPI-DEVICES): the fitted digest is 64 lowercase hex digits and a function of the fit (two equal
    fits, one digest); an unfitted model is refused. Printed, so the columns' digests of one source can be compared
    (the release's verification compares them, not this test)."""
    var x = List[Float32](length=_N * _D, fill=0.0)
    for i in range(_N):  # small-loop(fixture rows)
        x[i * _D] = Float32(i) * Float32(0.5)
        x[i * _D + 1] = Float32((i * 3) % 5) - Float32(2.0)
        x[i * _D + 2] = Float32(10.0) + Float32((i % 2) * 4)
    var a = StandardScaler()
    var b = StandardScaler()
    var text = String("")
    try:
        _ = a.digest()
    except error:
        text = String(error)
    _require(text.byte_length() > 0, "an unfitted StandardScaler's digest was not refused")
    a.fit(x, _N, _D)
    b.fit(x, _N, _D)
    if core_column()[2] == MODE_FAST:
        # a fast library's model has no digest, in digest_'s words (lane AUDIT-CAPIDEV)
        var refused = String("")
        try:
            _ = a.digest()
        except error:
            refused = String(error)
        _require(refused.startswith("AttributeError: digest_ exists in identical mode only"),
                 "a fast StandardScaler's digest was not refused: " + refused)
        return
    var da = a.digest()
    var db = b.digest()
    _require(da.byte_length() == 64, "StandardScaler digest length " + String(da.byte_length()))
    var digits = da.as_bytes()
    for k in range(len(digits)):  # small-loop(the 64 digits of one digest)
        var c = Int(digits[k])
        _require((c >= 48 and c <= 57) or (c >= 97 and c <= 102), "StandardScaler digest " + da + " is not lowercase hex")
    _require(da == db, "two equal StandardScaler fits gave digests " + da + " and " + db)
    print("mojo_api_smoke: digest StandardScaler " + da)


def abi10_case() raises:
    """ABI 10 (lane A3-R) on the Mojo API, each claim failing when its capability is wrong: the training digest and
    what the state runs on; a model file's bytes, its format tag and its load (the same predictions); clone (unfitted);
    a fit output sized from THIS input (`fit_outputs`, not the last fit); get_param; the INTEGERS / TEXTS values;
    call_named into the caller's dst (the same transform as `apply`); a setting-shaped attribute's rank."""
    var rows = 2 * _GROUP
    var x = List[Float32](length=rows * _D, fill=0.0)
    for g in range(2):  # small-loop(fixture groups)
        for i in range(_GROUP):  # small-loop(fixture rows)
            for j in range(_D):  # small-loop(fixture columns)
                x[(g * _GROUP + i) * _D + j] = Float32(g * 10) + Float32(((i + j) % 3) - 1) * Float32(0.25)
    var model = KMeans(n_clusters=2, random_state=7)
    model.fit(x, rows, _D)
    if core_column()[2] != MODE_FAST:
        var t = model.member.training_digest()
        _require(t.byte_length() == 64, "KMeans training digest length " + String(t.byte_length()))
    var used = model.member.used()
    _require(len(used) == 3 and (used[2] == 0 or used[2] == 1), "Member.used")
    # the model file: bytes, format tag, load (the same predictions; the class named)
    var bytes = model.member.save()
    _require(Member.format(bytes) == "mojolearn-kmeans-1", "KMeans model file format " + Member.format(bytes))
    var back = Member.load(bytes)
    _require(back.estimator() == "KMeans", "a loaded KMeans file is a " + back.estimator())
    var p1 = apply_int32(model.member, MEMBER_OP_PREDICT, x, rows, _D)
    var p2 = apply_int32(back, MEMBER_OP_PREDICT, x, rows, _D)
    for i in range(rows):  # small-loop(fixture rows)
        _require(p1[i] == p2[i], "the loaded KMeans predicts row " + String(i) + " differently")
    # clone: the settings, unfitted (its shape is refused)
    var twin = model.member.clone()
    var text = String("")
    try:
        _ = twin.shape()
    except error:
        text = String(error)
    _require(twin.estimator() == "KMeans" and text.byte_length() > 0, "a clone of a fitted KMeans is fitted")
    # a fit output sized from THIS input (5 rows of 7 features), fitted or not: n_clusters columns
    var size = model.member.fit_outputs(MEMBER_OP_TRANSFORM, 5, 7, 0)
    _require(size[0] == 5 and size[1] == 2, "KMeans fit_transform sized " + String(size[0]) + " x " + String(size[1]))
    var k = model.member.get_param("n_clusters")
    _require(Int(k.integer) == 2, "KMeans get_param n_clusters " + String(k.integer))
    var words: List[Int64] = [1, 2, 3, 4]
    var ints = named_integers(words, 2)
    _require(ints.cols == 2 and len(ints.exact) == 4 and ints.numbers[3] == 4.0, "named_integers")
    var items: List[String] = ["a", "b"]
    var listed = named_texts(items)
    _require(len(listed.texts) == 2 and listed.text == String("a") + chr(31) + String("b"), "named_texts")
    # call_named into the caller's dst: the transform `apply` gives
    var want = apply_float32(model.member, MEMBER_OP_TRANSFORM, x, rows, _D)
    var dst = List[Float32](length=rows * 2, fill=0.0)
    var named = model.member.call_named(MEMBER_OP_TRANSFORM, -1, f32_matrix(x, rows, _D, "X"), MemberMatrix(),
                                        MemberMatrix(), List[String](), List[SchemaValue](),
                                        out_matrix(dst, rows, 2, MEMBER_F32), MemberMatrix())
    _ = named.value
    for i in range(rows * 2):  # small-loop(fixture outputs)
        _require(dst[i] == want[i], "call_named transform element " + String(i))
    # a setting-shaped attribute: GaussianMixture covariances_ of covariance_type "full" is k x d x d
    var keys: List[String] = ["n_components", "covariance_type", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_text("full"))
    values.append(named_int(0))
    var mixture = Member("GaussianMixture", keys^, values^)
    mixture.fit(f32_matrix(x, rows, _D, "X"), MemberMatrix(), MemberMatrix(), 0)
    _ = len(x)  # (the fit read x through f32_matrix's view: named again so x outlives it, AGENTS.md part 6; was its last use)
    var shape = mixture.attribute_shape("covariances_")
    _require(shape[0] == 3 and shape[1] == 2 and shape[2] == _D and shape[3] == _D,
             "GaussianMixture(full) covariances_ shape rank " + String(shape[0]))


def _digest_text(answer: FunctionOutputs) raises -> String:
    """digest's one output "value" (its JSON text) as one String, whichever form the answer holds it in."""
    var k = answer.index("value")
    _require(k >= 0 and answer.present[k], "digest answered no value")
    var text = String("")
    for t in answer.texts[k]:  # small-loop(the one JSON text)
        text += t
    for v in answer.values[k]:  # small-loop(the JSON text's bytes, when answered as numbers)
        text += chr(Int(v))
    return text^


def second_wave_case() raises:
    """Lane adapt2: one light case per second-wave form (tuple texts, the digest structure builder, held arrays bound at
    construction and stepped in place, a class's constant)."""
    var tuples = List[List[String]]()
    var t1: List[String] = ["w", "1"]
    var t2: List[String] = ["b", "2"]
    tuples.append(t1^)
    tuples.append(t2^)
    var tt = named_tuple_texts(tuples)
    _require(len(tt.texts) == 2 and tt.texts[0] == "w" + chr(31) + "1", "tuple texts: one text per tuple")
    # lane adapters-thin (K5): digest(value) is ONE TREE; the core writes the structure text from it
    var d = DigestOf()
    d.tree.list(3)
    d.tree.none()
    d.tree.integer(3)
    d.tree.text_value("ab")
    # lane mojo-link-c: the TREE's node words as the C contract reads them (kind | count << 8, then the INT's value or a
    # TEXT's byte length + 1), checked here; the structure text the core writes from them ("l3;Ni3;s6162;" for this
    # value) is the core's, checked by its native check src/checks/native_tests/adapters_dedup_check.mojo (this
    # program no longer compiles core/member_param_tree.mojo `tree_digest_structure` to call it in process)
    var tree = d.tree.value()
    var want_words: List[Int64] = [Int64(TREE_LIST | (3 << 8)), 0, Int64(SCHEMA_VALUE_NONE), 0, Int64(SCHEMA_VALUE_INT), 3,
                                   Int64(SCHEMA_VALUE_TEXT), 3]
    _require(len(tree.numbers) == 4 and len(tree.texts) == 4 and len(tree.exact) == len(want_words),
             "digest TREE: " + String(len(tree.numbers)) + " nodes, " + String(len(tree.exact)) + " node words")
    for k in range(len(want_words)):  # small-loop(the 8 node words of one fixture value)
        _require(tree.exact[k] == want_words[k], "digest TREE node word " + String(k) + " is " + String(tree.exact[k])
                 + ", not " + String(want_words[k]))
    _require(tree.texts[3] == "ab", "digest TREE text leaf: " + tree.texts[3])
    # cxa-mojo-link: and through the C entry, that the core READS these words as the value they describe (the structure
    # text compare left with the in-process call): an equal tree digests the same, a tree differing in one text byte
    # does not
    var twin = DigestOf()
    twin.tree.list(3)
    twin.tree.none()
    twin.tree.integer(3)
    twin.tree.text_value("ab")
    var other = DigestOf()
    other.tree.list(3)
    other.tree.none()
    other.tree.integer(3)
    other.tree.text_value("ac")
    var dd = _digest_text(digest(d^))
    var dt = _digest_text(digest(twin^))
    var dx = _digest_text(digest(other^))
    _require(dd.byte_length() > 0 and dd == dt and dd != dx,
             "digest of a TREE through the C entry: " + dd + " / equal tree " + dt + " / other tree " + dx)
    var p: List[Float32] = [0.5, -1.0, 0.25]
    var g: List[Float32] = [0.25, 0.5, -0.5]
    var held = List[MemberMatrix]()
    held.append(f32_matrix(p, 1, 3, "params"))
    var opt = SGD(held, lr=0.5)
    var grads = List[MemberMatrix]()
    grads.append(f32_matrix(g, 1, 3, "grads"))
    _ = opt.step(grads)
    _require(p[0] == 0.375 and p[1] == -1.25 and p[2] == 0.5, "SGD stepped the held params in place")
    _ = len(p) + len(g)  # (alive past the views' last use: AGENTS.md part 6)
    # peak_lr is required (the core refuses ConstantLR() in Python's words: "missing 1 required positional argument")
    var schedule = ConstantLR(peak_lr=Optional[Value](Value.number(0.1)))
    _require(schedule.kind() == "constant", "the class's constant")


def forms_b_case() raises:
    """Lane forms-b: explicit folds made into the core's splitter (FoldPairs), a mismatched fold refused in origin/main's
    words, the named-value classes read back as given, a float32 state value pinned and lent (a small one copied), and
    a function output cut by its lengths output (FunctionOutputs.split / ints)."""
    var trains = List[List[Int]]()
    var tests = List[List[Int]]()
    var a: List[Int] = [0, 1, 2]
    var b: List[Int] = [3, 4]
    trains.append(a.copy())
    tests.append(b.copy())
    trains.append(b.copy())
    tests.append(a.copy())
    var folds = FoldPairs(trains, tests)
    _ = folds.value()
    var text = String("")
    try:
        var one = List[List[Int]]()
        one.append(a.copy())
        _ = FoldPairs(one, List[List[Int]]())
    except error:
        text = String(error)
    _require(text == "ValueError: each explicit fold must contain exactly train and test indices",
             "a fold of one side: " + text)
    var classes: List[String] = ["c", "a", "b"]
    var keys: List[String] = ["classes"]
    var values = List[SchemaValue]()
    values.append(Value.texts(classes).named())
    var mlb = Member(String("MultiLabelBinarizer"), keys^, values^)
    var got = mlb.get_param(String("classes"))
    _require(len(got.texts) == 3 and got.texts[0] == "c", "named-value classes read back as given")
    var pins = List[ArcPointer[List[Float32]]]()
    # (lane adapters-thin, row 9: every value is lent, whatever its size; the core decides view or copy)
    var small: List[Float32] = [1.0, 2.0]
    var lent_small = lend_f32(pins, small^, 0)
    _require(len(pins) == 1 and lent_small.lent_data == Int(pins[0][].unsafe_ptr()), "a small value is pinned and lent")
    var big = List[Float32](length=64, fill=0.5)
    var lent = lend_f32(pins, big^, 8)
    _require(len(pins) == 2 and lent.lent_data == Int(pins[1][].unsafe_ptr()), "a state-sized value is pinned and lent")
    # (lane adapters-thin, K3: a nested output's items as the core answers them; no cut here)
    var out = FunctionOutputs()
    out.names.append(String("edges"))
    out.names.append(String("n_bins"))
    var parts = List[List[Float64]]()
    var p0: List[Float64] = [1.0, 2.0]
    var p1: List[Float64] = [3.0, 4.0, 5.0]
    parts.append(p0^)
    parts.append(p1^)
    out.lists.append(parts^)
    out.lists.append(List[List[Float64]]())
    out.values.append(List[Float64]())
    var n_bins: List[Float64] = [3.0, 2.0]
    out.values.append(n_bins^)
    out.present.append(True)
    out.present.append(True)
    var cut = out.list(String("edges"))
    _require(len(cut) == 2 and len(cut[0]) == 2 and cut[1][0] == 3.0, "a nested output's items")
    var ints = out.ints(String("n_bins"))
    _require(len(ints) == 2 and ints[0] == 3, "an output's ints")


def _word(address: Int, k: Int) -> Int64:
    """Word k of the int64 words at `address` (a descriptor read back)."""
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[k]


def _byte(address: Int, k: Int) -> UInt8:
    return MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)[k]


def forms_c_case() raises:
    """Lane forms-c: THE TABLE X laid out as capi/mojolearn_core.h "A TABLE X" says, read back from its words: a float64
    numbers column lent by pointer (rank-1 strided), a text column with a missing cell as one CELLS piece (tags,
    offsets, UTF-8 back to back), a categorical as one CODES piece (0-based int32 codes, no flag) whose aux is its
    categories' CELLS piece; a text column given to a family other than GradientBoosting refused in the core's words;
    the notice categories 1 .. 7 named."""
    var t = Table()
    var nums: List[Float64] = [1.5, 2.5, 3.5]
    var nums_at = Int(nums.unsafe_ptr())
    t.add_numbers(nums^)
    var texts = List[Optional[String]]()
    texts.append(Optional[String](String("red")))
    texts.append(Optional[String](None))
    texts.append(Optional[String](String("blu")))
    t.add_texts(texts)
    var codes: List[Int32] = [1, -1, 0]
    var categories: List[String] = ["a", "b"]
    t.add_codes(codes^, categories)
    var view = t.matrix()
    _require(view.rows == 3 and view.cols == 3 and view.dtype == TABLE_X, "the table view: 3 x 3, TABLE_X")
    _require(_word(view.data, 0) == 3 and _word(view.data, 1) == 3 and _word(view.data, 2) == 3,
             "the table's rows, cols and pieces")
    var pieces = Int(_word(view.data, 3))
    var p0 = pieces
    _require(_word(p0, 0) == TABLE_COLUMN_NUMBERS and _word(p0, 1) == 0 and _word(p0, 2) == 3, "a numbers piece")
    var s0 = Int(_word(p0, 4))
    _require(Int(_word(s0, 0)) == nums_at and _word(s0, 1) == 1 and _word(s0, 2) == 1 and _word(s0, 6) == 3
             and _word(s0, 14) == 8, "a float64 column lent by pointer, rank 1, stride 8")
    var p1 = pieces + 8 * TABLE_COLUMN_WORDS
    _require(_word(p1, 0) == TABLE_COLUMN_CELLS and _word(p1, 1) == 1 and _word(p1, 2) == 3, "a cells piece")
    var tags = Int(_word(p1, 4))
    _require(_byte(tags, 0) == 3 and _byte(tags, 1) == 0 and _byte(tags, 2) == 3, "tags TEXT, NONE, TEXT")
    var offsets = Int(_word(p1, 7))
    _require(_word(offsets, 0) == 0 and _word(offsets, 1) == 3 and _word(offsets, 2) == 3 and _word(offsets, 3) == 6,
             "offsets 0 3 3 6")
    var bytes = Int(_word(p1, 6))
    _require(_byte(bytes, 0) == 114 and _byte(bytes, 3) == 98 and _byte(bytes, 5) == 117, "the UTF-8 'redblu'")
    var p2 = pieces + 16 * TABLE_COLUMN_WORDS
    _require(_word(p2, 0) == TABLE_COLUMN_CODES and _word(p2, 1) == 2 and _word(p2, 3) == 0 and _word(p2, 10) == 1,
             "a codes piece: 0-based (no flag), one category piece")
    var s2 = Int(_word(p2, 4))
    _require(_word(s2, 1) == 2 and _word(s2, 14) == 4, "int32 codes lent by pointer")
    var cat = Int(_word(p2, 5))
    _require(_word(cat, 0) == TABLE_COLUMN_CELLS and _word(cat, 1) == 2 and _word(cat, 2) == 2,
             "its categories as a cells piece of two rows")
    # a text column for a family that reads numbers only: refused in the core's words, before the fit
    var lr = Member(String("LinearRegression"), List[String](), List[SchemaValue]())
    var y: List[Float32] = [1.0, 2.0, 3.0]
    var refused = String("")
    try:
        lr.fit(view, f32_matrix(y, 3, 1, "y"), MemberMatrix(), 0)
    except error:
        refused = String(error)
    _ = t^  # The raw view borrows the table descriptor and column buffers through fit.
    _require(refused.startswith("TypeError: mojolearn: X column 1 holds text"), "a text column refused: " + refused)
    _ = len(y)
    _require(notice_category_name(4) == "DataConversionWarning" and notice_category_name(5) == "DeprecationWarning"
             and notice_category_name(6) == "ComplexWarning" and notice_category_name(7) == "NumericProfileSpeedWarning"
             and notice_category_name(8) == "FitFailedWarning",
             "the notice categories 4 .. 8 named")


def _hex64(text: String) -> Bool:
    """64 lower- or upper-case hex digits (a verify digest)."""
    var b = text.as_bytes()
    if len(b) != 64:
        return False
    for i in range(64):  # small-loop(one digest's digits)
        var c = Int(b[i])
        var digit = c >= ord("0") and c <= ord("9")
        if not (digit or (c >= ord("a") and c <= ord("f")) or (c >= ord("A") and c <= ord("F"))):
            return False
    return True


def verify_case() raises:
    """THE CORE VERIFY FROM MOJO (mojo_api/verify_generated.mojo; wave2 w2-mojo: the Mojo surface had no case), the
    claims of src/capi/tests/smoke_verify.h on this library's column: a fast library refuses the run; else no lane
    differs or is refused, a matched or owed lane's digest is 64 hex digits, a matched lane's digest is its reference,
    an owed lane has no reference, not_on_column only on the CPU or Apple column; IT CAN FAIL: MinMaxScaler's lane with
    its first input one ulp away changes its digest, and differs wherever the plain run matched; the coverage answers
    rows (estimators and functions), the count with a lane printed."""
    var column = core_column()
    if column[2] == MODE_FAST:
        var refused = False
        try:
            _ = verify()
        except:
            refused = True
        _require(refused, "a fast library's verify is refused")
        return
    var rows = verify()
    _require(len(rows) > 0, "the verify answers a row per lane")
    var plain = -1
    var owed = 0
    # lane w10-glcm (AGENTS.md "RELEASE-ONLY WORK": a stale reference in a round is RECORD OWED, never a red; the C smoke
    # capi/tests/smoke_verify.h and lean/Tests/Main.lean testVerify read the same word): a lane that DIFFERS from its
    # reference fails only under MOJOLEARN_VERIFY_STRICT=1 (the release run and the verify smoke set it); otherwise it is
    # counted and printed as record owed (MCMC's lane, run cpc1-0089)
    var strict = getenv("MOJOLEARN_VERIFY_STRICT") == "1"
    var stale = 0
    for i in range(len(rows)):  # small-loop(the report's rows)
        ref row = rows[i]
        if row.outcome == "differs":
            stale += 1
        _require(not strict or row.outcome != "differs", "verify lane " + row.lane + " differs: digest " + row.digest
                 + ", reference " + row.expected)
        _require(row.outcome != "refused", "verify lane " + row.lane + " was refused: " + row.text)
        if row.outcome == "matched" or row.outcome == "owed":
            _require(_hex64(row.digest), "verify lane " + row.lane + ": digest '" + row.digest
                     + "' is not 64 hex digits")
        if row.outcome == "matched":
            _require(row.digest == row.expected, "verify lane " + row.lane + " matched with digest " + row.digest
                     + " and reference " + row.expected)
        if row.outcome == "owed":
            owed += 1
            _require(row.expected.byte_length() == 0, "verify lane " + row.lane + " owed with a reference")
        if row.outcome == "not_on_column":
            _require(column[0] == DEVICE_CPU or column[1] == VENDOR_METAL,
                     "verify lane " + row.lane + " not_on_column on a CUDA / HIP column")
        if row.lane == "MinMaxScaler":
            plain = i
    if owed > 0:
        # (smoke_verify.h: OWED never reads as a pass, and is not a red: said in words)
        print("mojo_api_smoke: verify NOT VERIFIED: " + String(owed) + " of " + String(len(rows)) + " lanes owed")
    if stale > 0 and not strict:
        print("mojo_api_smoke: verify RECORD OWED: " + String(stale) + " of " + String(len(rows)) + " lanes differ from "
              + "a stale reference (MOJOLEARN_VERIFY_STRICT=1 fails on them)")
    _require(plain >= 0, "the verify has MinMaxScaler's lane")
    var tampered = verify(True)
    var t = -1
    for i in range(len(tampered)):  # small-loop(the tampered report's rows)
        if tampered[i].lane == "MinMaxScaler":
            t = i
    _require(t >= 0, "the tampered verify has MinMaxScaler's lane")
    _require(tampered[t].digest != rows[plain].digest, "MinMaxScaler's lane with its X[0] one ulp away gave the "
             + "untampered digest " + rows[plain].digest + ": the verify cannot fail")
    if rows[plain].outcome == "matched":
        _require(tampered[t].outcome == "differs", "MinMaxScaler's lane one ulp away: " + tampered[t].outcome
                 + ": the verify cannot fail")
    var coverage = verify_coverage()
    _require(len(coverage) > 0, "the verify coverage answers a row per estimator and function")
    var laned = 0
    for i in range(len(coverage)):  # small-loop(the coverage rows)
        if coverage[i].lane:
            laned += 1
    print("mojo_api_smoke: verify " + String(len(rows)) + " lanes, coverage " + String(laned) + " of "
          + String(len(coverage)) + " with a lane")


def _run_case(which: Int) raises:
    """Case `which` of `_CASE_NAMES` (the same order)."""
    if which == 0:
        forms_c_case()
    elif which == 1:
        forms_b_case()
    elif which == 2:
        second_wave_case()
    elif which == 3:
        named_case()
    elif which == 4:
        abi10_case()
    elif which == 5:
        digest_case()
    elif which == 6:
        minmax_case()
    elif which == 7:
        scaler_case()
    elif which == 8:
        kmeans_case()
    elif which == 9:
        linear_case()
    elif which == 10:
        forest_case()
    elif which == 11:
        core_admit_case()
    elif which == 12:
        text_labels_case()
    elif which == 13:
        stl_case()
    elif which == 14:
        y_only_fit_case()
    elif which == 15:
        arima_forecast_case()
    elif which == 16:
        function_case()
    elif which == 17:
        unrouted_case()
    elif which == 19:
        verify_case()
    elif which == 20:
        pipeline_case()
    elif which == 21:
        column_transformer_case()
    elif which == 22:
        nested_search_case()
    else:
        # the core's size rule for a query of another op's shape (core/schema "size_as": predict_log_proba as
        # predict_proba): this case is expected to pass
        sizing_case()


def main() raises:
    """EVERY case runs (cxa-mojo-link: was one unhandled exception at the first failing case, hiding every later one):
    one line per case, `mojo_api_smoke: <case> PASS` or `mojo_api_smoke: <case> FAIL: <the core's words>`, then the
    count line; exit 1 when any failed. The cases are independent units (each makes its own states; the error text is
    per calling thread; the adapter's process slots are locked), so the C rules allow them on several threads, but
    they run serially: a case is milliseconds of fixture work and most kinds take the core's one process-wide lock
    (capi/mojolearn_core.h THREADS), so threads would mostly wait on it; the conformance cases (function_case) are the
    bulk and a host splits those by process."""
    var names: List[String] = [
        "forms_c_case", "forms_b_case", "second_wave_case", "named_case", "abi10_case", "digest_case", "minmax_case",
        "scaler_case", "kmeans_case", "linear_case", "forest_case", "core_admit_case", "text_labels_case", "stl_case",
        "y_only_fit_case", "arima_forecast_case", "function_case", "unrouted_case", "sizing_case", "verify_case",
        "pipeline_case", "column_transformer_case", "nested_search_case",
    ]
    var failed = 0
    for k in range(len(names)):  # driver-loop: over the smoke's cases
        try:
            _run_case(k)
            print("mojo_api_smoke: " + names[k] + " PASS")
        except error:
            failed += 1
            print("mojo_api_smoke: " + names[k] + " FAIL: " + String(error))
    print("mojo_api_smoke: " + String(len(names) - failed) + " of " + String(len(names)) + " cases passed, "
          + String(failed) + " failed")
    if failed > 0:
        exit(1)
    print("mojo_api_smoke: PASS")
