# SPDX-License-Identifier: Apache-2.0
"""The paper's cross-language experiment, the Python program (experiments/paper/cross_language/README.md), through the
Python adapter over the C library (python_capi/mojolearn_capi, on PYTHONPATH; the library it loads is the one
MOJOLEARN_LIB_DIR and MOJOLEARN_LIB_NAME name). It only calls: one estimator with the experiment's settings, fit on the
input files (X a float32 array, the labels an int32 array), predict or predict_proba as the adapter returns it, and the
fitted-state digest (fitted_digest). Needs numpy.

    python xlang_paper.py <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> <features>

Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
"XLANG_PAPER error:" line on any error.
"""
import os
import sys

SETTINGS = {
    "kmeans": "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean "
              "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)",
    "random_forest": "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 "
                     "min_samples_leaf=1 min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 "
                     "bootstrap=True random_state=11 ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | "
                     "fit(X_train, y_train) | predict_proba(X_test)",
    "gradient_boosting": "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 "
                         "border_count=32 random_state=5 bootstrap_type=Bernoulli subsample=0.8 "
                         "leaf_estimation_method=Newton leaf_estimation_iterations=1 grow_policy=SymmetricTree "
                         "boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1 "
                         "feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 boost_from_average=False "
                         "numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)",
    "mlp": "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 "
           "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 "
           "beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | "
           "fit(X_train, y_train) | predict_proba(X_test)",
}


def run(argv):
    import numpy as np

    import mojolearn_capi as ml

    if len(argv) != 7:
        raise SystemExit("usage: xlang_paper.py <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>")
    algo, inputs, out = argv[1], argv[2], argv[3]
    n_train, n_test, d = int(argv[4]), int(argv[5]), int(argv[6])

    def read(name, dtype, count):
        a = np.fromfile(os.path.join(inputs, name), dtype=dtype)
        if a.size != count:
            raise ValueError("%s holds %d values, not %d" % (name, a.size, count))
        return a

    X = read("X_train.f32", "<f4", n_train * d).reshape(n_train, d)
    y = read("y_train.i32", "<i4", n_train)
    Xt = read("X_test.f32", "<f4", n_test * d).reshape(n_test, d)
    if algo == "kmeans":
        m = ml.KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=50, tol=0.0001, random_state=7,
                      metric="euclidean", oversampling_factor=2.0, numeric_mode="identical", device="cpu")
        m.fit(X)
        pred = m.predict(Xt)
    elif algo == "random_forest":
        m = ml.RandomForestClassifier(n_estimators=8, criterion="gini", max_depth=6, min_samples_split=2,
                                      min_samples_leaf=1, min_weight_fraction_leaf=0.0, max_features="sqrt",
                                      min_impurity_decrease=0.0, bootstrap=True, random_state=11, ccp_alpha=0.0,
                                      n_bins=128, numeric_mode="identical", device="cpu")
        m.fit(X, y)
        pred = m.predict_proba(Xt)
    elif algo == "gradient_boosting":
        m = ml.GradientBoostingClassifier(n_estimators=16, max_depth=4, learning_rate=0.1, l2_leaf_reg=3.0,
                                          border_count=32, random_state=5, bootstrap_type="Bernoulli", subsample=0.8,
                                          leaf_estimation_method="Newton", leaf_estimation_iterations=1,
                                          grow_policy="SymmetricTree", boosting_type="Plain", score_function="Cosine",
                                          random_strength=1.0, min_data_in_leaf=1, feature_border_type="GreedyLogSum",
                                          nan_mode="Min", feature_fraction=1.0, boost_from_average=False,
                                          numeric_mode="identical", device="cpu")
        m.fit(X, y)
        pred = m.predict_proba(Xt)
    elif algo == "mlp":
        m = ml.MLPClassifier(hidden_layer_sizes=16, activation="relu", solver="adam", alpha=0.0001, batch_size=32,
                             learning_rate="constant", learning_rate_init=0.001, max_iter=20, shuffle=True,
                             random_state=3, tol=0.0001, beta_1=0.9, beta_2=0.999, epsilon=1e-08,
                             n_iter_no_change=10, numeric_mode="identical", device="cpu")
        m.fit(X, y)
        pred = m.predict_proba(Xt)
    else:
        raise ValueError("unknown algorithm %s" % algo)
    digest = m.fitted_digest()

    a = np.asarray(pred)
    names = {("f", 4): "F32", ("f", 8): "F64", ("i", 4): "I32", ("i", 8): "I64"}
    dtype = names.get((a.dtype.kind, a.dtype.itemsize))
    if dtype is None:
        raise TypeError("the prediction's dtype is %s" % a.dtype)
    # the elements as the adapter returned them, row-major (C order), little-endian (the host's order: the entry
    # script checks); no conversion of the values
    with open(os.path.join(out, algo + ".pred"), "wb") as f:
        f.write(np.ascontiguousarray(a).tobytes())
    with open(os.path.join(out, algo + ".meta"), "w") as f:
        f.write("dtype=%s\nshape=%s\n" % (dtype, "x".join(str(n) for n in a.shape)))
    with open(os.path.join(out, algo + ".state"), "w") as f:
        f.write(digest)
    with open(os.path.join(out, algo + ".settings"), "w") as f:
        f.write(SETTINGS[algo])
    print("XLANG_PAPER python %s: state %s, %s %s" % (algo, digest, dtype, "x".join(str(n) for n in a.shape)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(sys.argv))
    except Exception as e:  # noqa: BLE001 - the error's text is the combination's record
        print("XLANG_PAPER error: %s: %s" % (type(e).__name__, e))
        sys.exit(1)
