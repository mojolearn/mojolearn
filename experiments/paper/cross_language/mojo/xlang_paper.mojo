# SPDX-License-Identifier: Apache-2.0
"""The paper's cross-language experiment, the Mojo program (experiments/paper/cross_language/README.md), through the
Mojo adapter (src/mojo_api: the generated estimator structs over the exported C functions, linked against the given
library as src/mojo_api/LINKING.md says; no core define, no core compile). It only calls: one estimator with the
experiment's settings, fit on the input files (X the file's float32 words, row-major; the int32 labels through the
int32 overload of `fit` with the classes word MEMBER_CLASSES_GIVEN, so `Member.fit` hands y AS GIVEN, the route every
other language's fit takes: the core encodes the labels and classes_ is int64 [0, 1]; a class count there would hand
class codes instead, a second route, src/mojo_api/member.mojo `_fit_named`), predict or predict_proba in the element
type the generated method returns, and the fitted-state digest (`Member.digest`).

    xlang_paper <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> <features>

Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
"XLANG_PAPER error:" line on any error. A test tool, not product code: small loops over a few thousand values.
"""
from std.collections.string import atol
from std.memory import bitcast
from std.sys import argv, exit

from mojo_api.capi_extern import MEMBER_CLASSES_GIVEN
from mojo_api.estimators_generated import GradientBoostingClassifier, KMeans, MLPClassifier, RandomForestClassifier
from mojo_api.member import Value


def settings_of(algo: String) -> String:
    if algo == "kmeans":
        return (
            "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean "
            + "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)"
        )
    if algo == "random_forest":
        return (
            "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 min_samples_leaf=1 "
            + "min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 bootstrap=True random_state=11 "
            + "ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"
        )
    if algo == "gradient_boosting":
        return (
            "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 border_count=32 "
            + "random_state=5 bootstrap_type=Bernoulli subsample=0.8 leaf_estimation_method=Newton "
            + "leaf_estimation_iterations=1 grow_policy=SymmetricTree boosting_type=Plain score_function=Cosine "
            + "random_strength=1.0 min_data_in_leaf=1 feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 "
            + "boost_from_average=False numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"
        )
    if algo == "mlp":
        return (
            "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 "
            + "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 "
            + "beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | "
            + "fit(X_train, y_train) | predict_proba(X_test)"
        )
    return String("")


def read_bytes(path: String, count: Int) raises -> List[UInt8]:
    var raw = List[UInt8]()
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        for k in range(len(body)):  # small-loop(file bytes)
            raw.append(body[k])
    if len(raw) != count:
        raise Error(path + " is " + String(len(raw)) + " bytes, not " + String(count))
    return raw^


def word32(b: List[UInt8], k: Int) -> UInt32:
    return (
        b[k].cast[DType.uint32]()
        | (b[k + 1].cast[DType.uint32]() << 8)
        | (b[k + 2].cast[DType.uint32]() << 16)
        | (b[k + 3].cast[DType.uint32]() << 24)
    )


def read_f32(path: String, count: Int) raises -> List[Float32]:
    var b = read_bytes(path, count * 4)
    var values = List[Float32](capacity=count)
    for i in range(count):  # small-loop(input values)
        values.append(bitcast[DType.float32](word32(b, 4 * i)))
    return values^


def read_i32(path: String, count: Int) raises -> List[Int32]:
    var b = read_bytes(path, count * 4)
    var values = List[Int32](capacity=count)
    for i in range(count):  # small-loop(input values)
        values.append(bitcast[DType.int32](word32(b, 4 * i)))
    return values^


def append32(mut b: List[UInt8], u: UInt32):
    for k in range(4):  # small-loop(bytes of a word)
        b.append(((u >> UInt32(8 * k)) & 0xFF).cast[DType.uint8]())


def append64(mut b: List[UInt8], u: UInt64):
    for k in range(8):  # small-loop(bytes of a word)
        b.append(((u >> UInt64(8 * k)) & 0xFF).cast[DType.uint8]())


def write_bytes(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))
    _ = bytes


def write_text(path: String, text: String) raises:
    with open(path, "w") as fh:
        fh.write(text)


def finish(out_dir: String, algo: String, var bytes: List[UInt8], dtype: String, rows: Int, count: Int,
           digest: String) raises:
    """The prediction's words (row-major, as the generated method returned them), its dtype and shape, the digest and
    the settings text. (`out` is a reserved word in Mojo: the directory is `out_dir`.)"""
    var cols = count // rows if rows > 0 else 0
    var shape = String(rows) + "x" + String(cols)
    write_bytes(out_dir + "/" + algo + ".pred", bytes)
    write_text(out_dir + "/" + algo + ".meta", "dtype=" + dtype + "\nshape=" + shape + "\n")
    write_text(out_dir + "/" + algo + ".state", digest)
    write_text(out_dir + "/" + algo + ".settings", settings_of(algo))
    print("XLANG_PAPER mojo " + algo + ": state " + digest + ", " + dtype + " " + shape)


def words_i32(values: List[Int32]) -> List[UInt8]:
    var b = List[UInt8](capacity=len(values) * 4)
    for i in range(len(values)):  # small-loop(output values)
        append32(b, bitcast[DType.uint32](values[i]))
    return b^


def words_f32(values: List[Float32]) -> List[UInt8]:
    var b = List[UInt8](capacity=len(values) * 4)
    for i in range(len(values)):  # small-loop(output values)
        append32(b, bitcast[DType.uint32](values[i]))
    return b^


def words_f64(values: List[Float64]) -> List[UInt8]:
    var b = List[UInt8](capacity=len(values) * 8)
    for i in range(len(values)):  # small-loop(output values)
        append64(b, bitcast[DType.uint64](values[i]))
    return b^


def run() raises:
    var args = argv()
    if len(args) != 7:
        raise Error("usage: xlang_paper <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>")
    var algo = String(args[1])
    var inputs = String(args[2])
    var out_dir = String(args[3])
    var n_train = atol(String(args[4]))
    var n_test = atol(String(args[5]))
    var d = atol(String(args[6]))
    var x = read_f32(inputs + "/X_train.f32", n_train * d)
    var y = read_i32(inputs + "/y_train.i32", n_train)
    var xt = read_f32(inputs + "/X_test.f32", n_test * d)
    if algo == "kmeans":
        var model = KMeans(
            n_clusters=3, init="k-means++", n_init=1, max_iter=50, tol=0.0001, random_state=7, metric="euclidean",
            oversampling_factor=2.0, numeric_mode=String("identical"), device=String("cpu"),
        )
        model.fit(x, n_train, d)
        var pred = model.predict(xt, n_test, d)
        finish(out_dir, algo, words_i32(pred), "I32", n_test, len(pred), model.member.digest())
    elif algo == "random_forest":
        var model = RandomForestClassifier(
            n_estimators=8, criterion="gini", max_depth=Int(6), min_samples_split=2, min_samples_leaf=1,
            min_weight_fraction_leaf=0.0, max_features=Value.text("sqrt"), min_impurity_decrease=0.0, bootstrap=True,
            random_state=Int(11), ccp_alpha=0.0, n_bins=128, numeric_mode=String("identical"), device=String("cpu"),
        )
        model.fit(x, y, n_train, d, MEMBER_CLASSES_GIVEN)
        var pred = model.predict_proba(xt, n_test, d)
        finish(out_dir, algo, words_f64(pred), "F64", n_test, len(pred), model.member.digest())
    elif algo == "gradient_boosting":
        var model = GradientBoostingClassifier(
            n_estimators=Int(16), max_depth=Int(4), learning_rate=Float64(0.1), l2_leaf_reg=Float64(3.0),
            border_count=32, random_state=5, bootstrap_type=String("Bernoulli"), subsample=Float64(0.8),
            leaf_estimation_method=String("Newton"), leaf_estimation_iterations=Int(1),
            grow_policy=String("SymmetricTree"), boosting_type=String("Plain"), score_function=String("Cosine"),
            random_strength=Float64(1.0), min_data_in_leaf=1, feature_border_type="GreedyLogSum", nan_mode="Min",
            feature_fraction=1.0, boost_from_average=Value.boolean(False), numeric_mode=String("identical"),
            device=String("cpu"),
        )
        model.fit(x, y, n_train, d, MEMBER_CLASSES_GIVEN)
        var pred = model.predict_proba(xt, n_test, d)
        finish(out_dir, algo, words_f32(pred), "F32", n_test, len(pred), model.member.digest())
    elif algo == "mlp":
        var model = MLPClassifier(
            hidden_layer_sizes=Value.integer(16), activation="relu", solver="adam", alpha=0.0001,
            batch_size=Value.integer(32), learning_rate="constant", learning_rate_init=0.001, max_iter=20,
            shuffle=True, random_state=Int(3), tol=0.0001, beta_1=0.9, beta_2=0.999, epsilon=1e-08,
            n_iter_no_change=10, numeric_mode=String("identical"), device=String("cpu"),
        )
        model.fit(x, y, n_train, d, MEMBER_CLASSES_GIVEN)
        var pred = model.predict_proba(xt, n_test, d)
        finish(out_dir, algo, words_f32(pred), "F32", n_test, len(pred), model.member.digest())
    else:
        raise Error("unknown algorithm " + algo)


def main() raises:
    try:
        run()
    except error:
        print("XLANG_PAPER error: " + String(error))
        exit(1)
