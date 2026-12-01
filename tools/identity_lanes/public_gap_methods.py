# SPDX-License-Identifier: Apache-2.0
# Public endpoints absent from the 2026-10-23 changed-method coverage audit.
# These lanes consume the actual public answers. They remain OWED until real
# frozen runs and the existing reference/admission process qualify them.
# Sizes below are small correctness fixtures, never product dispatch rules.


@lane("public-theta-variants")
def _(ml, X, yc, yr, Xh=None):
    y = np.ascontiguousarray(X[:96, :3].T, dtype=np.float32)
    dynamic = ml.DynamicTheta(season_length=1, alpha=0.3).fit(y)
    optimized = ml.OptimizedTheta(season_length=1, alpha=0.3).fit(y)
    return _fit(dict(dynamic=_h(dynamic.predict(9)["mean"], dynamic.info_),
                     optimized=_h(optimized.predict(9)["mean"], optimized.info_)))


@lane("public-numeric-metadata")
def _(ml, X, yc, yr, Xh=None):
    # Everything through the lane's `ml` (the device view), never an import of
    # the package (vdv-fragfix, 2026-11-24). catboost_auto_learning_rate,
    # johnson_lindenstrauss_min_dim and training.vendor_used take no `device`,
    # so the lane is one-sided (declared below): it runs on the CPU side only.
    ensemble, training = ml.ensemble, ml.training
    rates = [ensemble.catboost_auto_learning_rate("Logloss", 10000, 1000, False, False),
             ensemble.catboost_auto_learning_rate("RMSE", 200000, 1000, False, True)]
    missing = ensemble.catboost_auto_learning_rate("MAE", 1000, 1000, False, True)
    dimensions = [ml.johnson_lindenstrauss_min_dim(n, eps=eps)
                  for n, eps in ((1, 0.2), (17, 0.25), (1000, 0.4))]
    vendor = training.vendor_used(numeric_mode="identical")
    # training.vendor_used takes no `device`: it reads the process's training
    # binding, the installation's own (`ml.vendor()`, a process reader), on
    # either side. An equality of two process facts, never a side choice.
    if vendor != ml.vendor():
        raise AssertionError("training.vendor_used disagrees with the installation's backend")
    # An estimator's own read-backs (NumericModeMixin.numeric_mode_used / vendor_used through the native
    # mode metadata: x_ann_* and x_cluster_* on the GPU side, the host bindings' exports on the CPU side).
    # The estimators are built through the view, so they are on the running side; checked against that
    # side's backend name (`_side_vendor`), not hashed, so the digest keeps its bits.
    for est in (ml.TSNE(random_state=5), ml.MiniBatchKMeans(n_clusters=2, random_state=5)):  # glue: two classes
        if est.numeric_mode_used() != "identical" or est.vendor_used() != _side_vendor(ml):
            raise AssertionError(f"{type(est).__name__}.numeric_mode_used/vendor_used disagree with the running side")
    return _fit(dict(rates=_h(np.asarray(rates, dtype=np.float64)),
                     dimensions=_h(np.asarray(dimensions, dtype=np.int64)),
                     metadata=_h(np.asarray([missing is None, vendor in ("cpu", "metal", "cuda", "hip")], dtype=np.uint8))))


_one_sided("public-numeric-metadata", missing="gpu",
           reason="catboost_auto_learning_rate (host only by decision), johnson_lindenstrauss_min_dim and "
                  "training.vendor_used take no device=, so the GPU side cannot be selected through the public parameter")


@lane("public-sparse-encode")
def _(ml, X, yc, yr, Xh=None):
    rows = np.ascontiguousarray(X[:32, :6], dtype=np.float32)
    dictionary = np.eye(6, dtype=np.float32)
    threshold = ml.sparse_encode(rows, dictionary, algorithm="threshold", alpha=0.125,
                                 numeric_mode="identical")
    lasso = ml.sparse_encode(rows, dictionary, algorithm="lasso_cd", alpha=0.125,
                             max_iter=30, numeric_mode="identical")
    omp = ml.sparse_encode(rows, dictionary, algorithm="omp", n_nonzero_coefs=2,
                           numeric_mode="identical")
    return _fit(dict(threshold=_h(threshold), lasso=_h(lasso), omp=_h(omp)))


@lane("public-residual-dropout")
def _(ml, X, yc, yr, Xh=None):
    training = ml.training   # through the view: the running side
    values = np.ascontiguousarray(X[:16, :8], dtype=np.float32)
    residual = np.ascontiguousarray(X[16:32, :8], dtype=np.float32)
    gradient = np.ascontiguousarray(X[32:48, :8], dtype=np.float32)
    forward = training.residual_dropout(values, residual, p=0.375, seed=42, stream=3, offset=17)
    dvalues, dresidual = training.residual_dropout_backward(gradient, p=0.375, seed=42, stream=3, offset=17)
    plain = training.residual_dropout(values, residual, p=0.0, seed=42)
    return _fit(dict(forward=_h(forward), dvalues=_h(dvalues), dresidual=_h(dresidual), plain=_h(plain)))


@lane("public-scorer-factories")
def _(ml, X, yc, yr, Xh=None):
    ms, metrics = ml.model_selection, ml.metrics   # through the view: the running side
    rows = np.ascontiguousarray(X[:48, :4], dtype=np.float32)
    target = np.ascontiguousarray(yr[:48], dtype=np.float32)
    splitter = ms.check_cv(3, target, classifier=False)
    folds = list(splitter.split(rows, target))
    names = ms.get_scorer_names()
    if "r2" not in names or names != sorted(set(names)):
        raise AssertionError("get_scorer_names must expose unique sorted supported names")
    model = ml.Ridge(alpha=1.0, numeric_mode="identical").fit(rows, target)
    named = ms.get_scorer("r2")
    made = ms.make_scorer(metrics.r2_score, response_method="predict", numeric_mode="identical")
    values = np.asarray([named(model, rows, target), made(model, rows, target)], dtype=np.float64)
    # Lane mf-score8: the scorers typed in the search RUN (core/msel_scorer_run.mojo): a light search per new row,
    # each digested by its mean test scores (a regression search over shifted positive targets, a classifier
    # search over three classes, and a regression scorer over the classifier's integer labels).
    positive = np.ascontiguousarray(np.abs(target) + np.float32(0.5), dtype=np.float32)
    labels = np.arange(len(rows), dtype=np.int64) % 3
    typed = []
    for scorer in (ms.make_scorer(metrics.mean_pinball_loss, alpha=0.3, greater_is_better=False),  # glue: fixtures
                   ms.make_scorer(metrics.d2_tweedie_score, power=0),
                   ms.make_scorer(metrics.mean_tweedie_deviance, power=1.5, greater_is_better=False),
                   ms.make_scorer(metrics.r2_score, force_finite=False, multioutput="raw_values")):
        search = ms.GridSearchCV(ml.Ridge(numeric_mode="identical"), {"alpha": [0.5, 2.0]}, cv=3, scoring=scorer,
                                 n_jobs=1, error_score="raise", refit=False).fit(rows, positive)
        typed.append(search.cv_results_["mean_test_score"])
    for scorer in (ms.make_scorer(metrics.cohen_kappa_score, weights="linear"),  # glue: fixtures
                   ms.make_scorer(metrics.accuracy_score, normalize=False),
                   ms.make_scorer(metrics.balanced_accuracy_score, adjusted=True),
                   "neg_mean_squared_error"):
        search = ms.GridSearchCV(ml.LogisticRegression(max_iter=30), {"C": [0.5, 2.0]}, cv=3, scoring=scorer,
                                 n_jobs=1, error_score="raise", refit=False).fit(rows, labels)
        typed.append(search.cv_results_["mean_test_score"])
    # Lane mf-score8 round b: scikit-learn 1.9's names in the scorer table this lane hashes (`names` moves with
    # them: neg_max_error, d2_log_loss_score, d2_brier_score, the likelihood ratios) and the scorers typed with
    # them, over two classes.
    binary = (np.arange(len(rows), dtype=np.int64) % 2)
    for scorer in ("d2_log_loss_score", "positive_likelihood_ratio",  # glue: fixtures
                   ms.make_scorer(metrics.hinge_loss, response_method="decision_function", greater_is_better=False),
                   ms.make_scorer(metrics.roc_auc_score, response_method="predict_proba", max_fpr=0.5)):
        search = ms.GridSearchCV(ml.LogisticRegression(max_iter=30), {"C": [0.5, 2.0]}, cv=3, scoring=scorer,
                                 n_jobs=1, error_score="raise", refit=False).fit(rows, binary)
        typed.append(search.cv_results_["mean_test_score"])
    # Lane mf-rows8c: scoring=None over kinds whose member publishes no score (the typed 'r2' / 'accuracy' scorer
    # the class's score is) and GaussianMixture's member score (its public score's entry words).
    own = []
    for est, grid, target_rows in (  # glue: fixtures
            (ml.RandomForestRegressor(n_estimators=3, random_state=0, numeric_mode="identical"),
             {"max_depth": [2, 3]}, target),
            (ml.KNeighborsClassifier(numeric_mode="identical"), {"n_neighbors": [3, 5]}, labels),
            (ml.GaussianMixture(random_state=0, numeric_mode="identical"), {"n_components": [1, 2]}, None)):
        search = ms.GridSearchCV(est, grid, cv=3, n_jobs=1, error_score="raise", refit=False)
        search = search.fit(rows) if target_rows is None else search.fit(rows, target_rows)
        own.append(search.cv_results_["mean_test_score"])
    # Lane mf-rows8a: the binary label scorers on a regressor (a fully grown tree's integral float predictions
    # over {0, 1} targets, and {0, 2} targets whose absent pos_label=1 each side refuses: error_score), a bool
    # pos_label and a labels kwarg the doors refuse (error_score), digested by their mean test scores.
    rows8a = []
    for scorer, y in (("f1", binary.astype(np.float32)), ("jaccard", binary.astype(np.float32)),  # glue: fixtures
                      ("precision", (2 * binary).astype(np.float32))):
        search = ms.GridSearchCV(ml.DecisionTreeRegressor(random_state=0), {"max_depth": [None, 3]}, cv=3,
                                 scoring=scorer, n_jobs=1, error_score=-7.0, refit=False).fit(rows, y)
        rows8a.append(search.cv_results_["mean_test_score"])
    for scorer in (ms.make_scorer(metrics.f1_score, pos_label=True),  # glue: fixtures
                   ms.make_scorer(metrics.f1_score, average="macro", labels=[0, 0])):
        search = ms.GridSearchCV(ml.LogisticRegression(max_iter=30), {"C": [0.5, 2.0]}, cv=3, scoring=scorer,
                                 n_jobs=1, error_score=-7.0, refit=False).fit(rows, binary)
        rows8a.append(search.cv_results_["mean_test_score"])
    # Lane mf-rows8b: a multi-output classifier's target (two outputs of 3 and 4 labels) scored by r2 over its
    # labels' values, and by accuracy (each side refuses 'multiclass-multioutput is not supported': error_score);
    # a multi-capable member on a 1-D target scored natively. Digested by their mean test scores.
    rows8b = []
    two = np.stack([np.asarray(labels, dtype=np.int64) % 3,
                    (np.arange(len(rows), dtype=np.int64) % 4) * 10], axis=1)
    for scorer, y in (("r2", two), ("accuracy", two), ("accuracy", np.asarray(labels))):  # glue: fixtures
        search = ms.GridSearchCV(ml.KNeighborsClassifier(numeric_mode="identical"), {"n_neighbors": [3, 5]}, cv=3,
                                 scoring=scorer, n_jobs=1, error_score=-7.0, refit=False).fit(rows, y)
        rows8b.append(search.cv_results_["mean_test_score"])
    # Lane mf-rows8d: StratifiedShuffleSplit over a multi-output classifier's target inside the search member (an
    # outer search over one all-rows fold refits the inner search as its member): the split stratifies on each
    # row's joined label words (core/ensemble_member.mojo `_joined_rows`, bindings/msel_split_spec_run.mojo
    # `msel_joined_row_codes`). Digested by the inner search's mean test scores.
    every = np.arange(len(rows))
    joined = np.stack([np.asarray(labels, dtype=np.int64) % 2, every % 2 + 3], axis=1)
    inner = ms.GridSearchCV(ml.MultiOutputClassifier(ml.KNeighborsClassifier(numeric_mode="identical")),
                            {"estimator__n_neighbors": [3, 5]}, scoring="r2", n_jobs=1, error_score="raise",
                            cv=ms.StratifiedShuffleSplit(n_splits=2, test_size=0.5, random_state=0))
    outer = ms.GridSearchCV(inner, {"refit": [True]}, cv=[(every, every)], scoring="r2", n_jobs=1,
                            error_score="raise").fit(rows, joined)
    rows8d = [outer.best_estimator_.cv_results_["mean_test_score"]]
    # Lane mf-r9c: probability scorers on a multi-output classifier (a two-output 0/1 target: multilabel classes,
    # NOT IMPLEMENTED per side; the 3- and 4-label target: the per-output list's check_array words; both
    # error_score), the dual 'roc_auc' scorer with multi_class='ovr' (KNN's predict_proba scores; LogisticRegression's
    # decision rows do not sum to one: error_score) and r2 over a binary classifier's predict_proba column.
    # Digested by their mean test scores.
    r9c = []
    pair = np.stack([np.asarray(labels, dtype=np.int64) % 2, np.arange(len(rows), dtype=np.int64) % 2], axis=1)
    for scorer, y in (("roc_auc", pair), ("neg_log_loss", two)):  # glue: fixtures
        search = ms.GridSearchCV(ml.KNeighborsClassifier(numeric_mode="identical"), {"n_neighbors": [3, 5]}, cv=3,
                                 scoring=scorer, n_jobs=1, error_score=-7.0, refit=False).fit(rows, y)
        r9c.append(search.cv_results_["mean_test_score"])
    dual_ovr = ms.make_scorer(metrics.roc_auc_score, response_method=("decision_function", "predict_proba"),
                              multi_class="ovr")
    for scorer, est, grid, y in (  # glue: fixtures
            (dual_ovr, ml.KNeighborsClassifier(numeric_mode="identical"), {"n_neighbors": [3, 5]}, labels),
            (dual_ovr, ml.LogisticRegression(max_iter=30), {"C": [0.5, 2.0]}, labels),
            (ms.make_scorer(metrics.r2_score, response_method="predict_proba"), ml.LogisticRegression(max_iter=30),
             {"C": [0.5, 2.0]}, binary)):
        search = ms.GridSearchCV(est, grid, cv=3, scoring=scorer, n_jobs=1, error_score=-7.0,
                                 refit=False).fit(rows, y)
        r9c.append(search.cv_results_["mean_test_score"])
    # Lane mf-r9d: r2 over a binary classifier's predict_log_proba column (the log in the member's precision before
    # the RUN's float32 narrowing) and 'roc_auc' over a non-classifier's own columns (GaussianMixture's
    # predict_proba against float 0/1 targets: one component scores its one column, two refuse the (n, 2) block in
    # column_or_1d's words: error_score). Digested by their mean test scores.
    r9d = []
    for scorer, est, grid, y in (  # glue: fixtures
            (ms.make_scorer(metrics.r2_score, response_method="predict_log_proba"),
             ml.LogisticRegression(max_iter=30), {"C": [0.5, 2.0]}, binary),
            ("roc_auc", ml.GaussianMixture(random_state=0, numeric_mode="identical"), {"n_components": [1, 2]},
             binary.astype(np.float64))):
        search = ms.GridSearchCV(est, grid, cv=3, scoring=scorer, n_jobs=1, error_score=-7.0,
                                 refit=False).fit(rows, y)
        r9d.append(search.cv_results_["mean_test_score"])
    return _fit(dict(scores=_h(values),
                     r9c=_h(*[np.asarray(v, dtype=np.float64) for v in r9c]),
                     r9d=_h(*[np.asarray(v, dtype=np.float64) for v in r9d]),
                     rows8a=_h(*[np.asarray(v, dtype=np.float64) for v in rows8a]),
                     rows8b=_h(*[np.asarray(v, dtype=np.float64) for v in rows8b]),
                     rows8d=_h(*[np.asarray(v, dtype=np.float64) for v in rows8d]),
                     folds=_h(*[np.asarray(indices, dtype=np.int64) for pair in folds for indices in pair]),
                     names=_h(np.frombuffer("\n".join(names).encode("utf-8"), dtype=np.uint8)),
                     typed=_h(*[np.asarray(v, dtype=np.float64) for v in typed]),
                     own=_h(*[np.asarray(v, dtype=np.float64) for v in own])))


@lane("public-validation-learning-curves")
def _(ml, X, yc, yr, Xh=None):
    ms = ml.model_selection   # through the view: the running side
    rows = np.ascontiguousarray(X[:48, :4], dtype=np.float32)
    target = np.ascontiguousarray(yr[:48], dtype=np.float32)
    model = ml.Ridge(numeric_mode="identical")
    train, test = ms.validation_curve(model, rows, target, param_name="alpha", param_range=[0.5, 2.0],
                                       cv=3, scoring="neg_mean_squared_error", n_jobs=1, error_score="raise")
    sizes, learning_train, learning_test = ms.learning_curve(model, rows, target, train_sizes=[0.5, 1.0],
                                                             cv=3, scoring="neg_mean_squared_error", n_jobs=1,
                                                             error_score="raise")
    return _fit(dict(validation=_h(train, test), learning=_h(sizes, learning_train, learning_test)))


@lane("public-randomized-search")
def _(ml, X, yc, yr, Xh=None):
    ms, metrics = ml.model_selection, ml.metrics   # through the view: the running side
    rows = np.ascontiguousarray(X[:48, :4], dtype=np.float32)
    target = np.ascontiguousarray(yr[:48], dtype=np.float32)
    regression = ms.RandomizedSearchCV(ml.Ridge(numeric_mode="identical"), {"alpha": [0.5, 2.0]},
                                       n_iter=2, random_state=7, cv=3, n_jobs=1, error_score="raise").fit(rows, target)
    labels = np.arange(len(rows), dtype=np.int64) % 2
    classifier = ms.RandomizedSearchCV(ml.LogisticRegression(max_iter=30),
                                       {"C": [0.5, 2.0]}, n_iter=2, random_state=7, cv=3,
                                       n_jobs=1, error_score="raise").fit(rows, labels)
    reconstruction = ms.make_scorer(metrics.mean_squared_error, greater_is_better=False,
                                     response_method="transform", numeric_mode="identical")
    transformer = ms.RandomizedSearchCV(ml.StandardScaler(numeric_mode="identical"), {"with_mean": [False, True]},
                                        n_iter=2, random_state=7, scoring=reconstruction, cv=3,
                                        n_jobs=1, error_score="raise").fit(rows, rows)
    # classes_ (lane arms-all-api-4, 2026-12-01): the classifier search's labels; before, only the generic attrs lane
    # read RandomizedSearchCV.classes_, on a regression search no GPU fault arm reaches
    return _fit(dict(regression=_h(regression.predict(rows), np.float64(regression.score(rows, target))),
                     probability=_h(classifier.predict_proba(rows)), decision=_h(classifier.decision_function(rows)),
                     transformed=_h(transformer.transform(rows)), classes=_h(np.asarray(classifier.classes_))))


_batch_decl("n/a:coverage-probe (the lane checks public call paths the release audit found no lane for; "
            "its outputs are train parts, digested whole)",
            "public-theta-variants", "public-numeric-metadata", "public-sparse-encode", "public-residual-dropout",
            "public-scorer-factories", "public-validation-learning-curves", "public-randomized-search")
