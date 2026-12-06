/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2c.h: THE TREE FAMILIES FROM PLAIN C (lane fam2-c, family wave pass 2, 2026-12-06). Included by
 * capi/tests/capi_smoke.c after its helpers (it uses OK, CHECK, REFUSED, EXPECT_TEXT, last_error and the conformance
 * arrays of conformance.h; put the include just before `int main`), and run by `smoke_fam2c()` from main, after
 * devices_case.
 *
 * One case per estimator class the C path now serves, each made BY NAME with non-default parameters, fitted on the
 * shared conformance fixture (12 rows x 3: two groups of 6 rows around 0 and around 10; y = the row number; codes =
 * row / 6), every method called, every attribute read, one refusal with its exact text, and the fitted digest printed
 * on an identical library (two equal fits give one digest). Expectations are properties or the Python behaviour
 * (file:line beside each), never invented numbers:
 *   DecisionTreeClassifier(max_depth=3)            max_leaf_nodes with splitter='best' (tree.json unread_text; lane
 *                                                  M-TREES: splitter='random' is served, capi/tests/smoke_p3trees.h)
 *   DecisionTreeRegressor(max_depth=4)             criterion='poisson' on a negative y (core/forest_config_run.mojo
 *                                                  `forest_target_check`, the RandomForest words)
 *   ExtraTreesClassifier(n_estimators=5, random_state=0)   criterion='mse' (core/schema/extra_trees.json enum_text)
 *   ExtraTreesRegressor(n_estimators=5, random_state=0)    n_jobs=2 (refuse_unless_default)
 *   IsolationForest(n_estimators=10, random_state=0)       contamination='bogus' (isolation_forest.json)
 *   DARTRegressor(n_estimators=5, min_child_samples=2)     learning_rate=0.0 at construction
 *   DARTClassifier(n_estimators=5, min_child_samples=2)    drop_seed=-1 at construction
 *   GradientBoosting, GradientBoostingClassifier, GradientBoostingRegressor, OrderedRMSE,
 *   ExperimentalTwoLevelFeatureFreq: c_pending (the GBDT validator pass): refused by name in their schema words.
 * Also: the five families route on this library's column (mojolearn_member_route_check) and serve exactly its device;
 * on a GPU column Gbdt is refused and serves none (core/member_route_rows_fam2c.mojo, THE GBDT GPU GUARD).
 * Classifiers are fitted on numeric labels {0.0, 1.0} (float64, MOJOLEARN_CLASSES_LABELS: the core encodes them), so
 * predict writes labels and score takes labels, as core_admit_case does for the RandomForest. Every float output is
 * asked as float64 (the core casts the member's float32 once), every label output as float64.
 */

#define FAM2C_N MOJOLEARN_CONFORMANCE_ROWS
#define FAM2C_D MOJOLEARN_CONFORMANCE_COLS

static int64_t fam2c_column_device = -1, fam2c_column_mode = -1;

/* the fitted digest of a state into `text` (65 bytes) on an identical library, printed; "" on a fast library (a fast
 * state has no digest: devices_case checks that refusal's words) and for an estimator whose digest is refused in
 * words (lane CAPI-STATE: capi_smoke.c `digest_or_refused`, as its conformance case says; it checks the 64 hex digits
 * of a served one, so `fam2c_is_hex64` is gone) */
static void fam2c_digest(const char *est, int64_t family, int64_t state, char *text) {
    text[0] = '\0';
    if (fam2c_column_mode != MOJOLEARN_MODE_IDENTICAL) return;
    int served = digest_or_refused(est, family, state, text);
    printf("capi_smoke: fam2c digest %s %s\n", est, served ? text : "refused");
}

static int64_t fam2c_fit(int64_t family, int64_t state, const void *y, int64_t y_dtype, int64_t classes) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32,
                                y, y ? FAM2C_N : 0, y ? 1 : 0, y ? y_dtype : MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* op over the fixture's rows into dst (FAM2C_N x cols of dtype); cols and dtype from mojolearn_member_outputs */
static int64_t fam2c_apply(int64_t family, int64_t state, int64_t op, void *dst, int64_t cols, int64_t dtype) {
    return mojolearn_member_call(family, state, op, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, dst, FAM2C_N, cols, dtype, 0, NULL);
}

static int64_t fam2c_cols(int64_t family, int64_t state, int64_t op, const char *what) {
    int64_t cols = -1, dtype = -2;
    OK(mojolearn_member_outputs(family, state, op, 0, 0, FAM2C_D, 0, NULL, &cols, &dtype));
    CHECK(cols >= 1 && cols <= 16, "%s: %lld output columns", what, (long long)cols);
    return cols >= 1 && cols <= 16 ? cols : 1;
}

static int64_t fam2c_attr_i64(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1, v = -1;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, -1, &r, &c, &t));
    CHECK(r == 1 && c == 1 && t == MOJOLEARN_DTYPE_I64, "%s.%s: %lld x %lld dtype %lld", est, name, (long long)r,
          (long long)c, (long long)t);
    return v;
}

static double fam2c_attr_f64(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    double v = NAN;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r == 1 && c == 1, "%s.%s: %lld x %lld", est, name, (long long)r, (long long)c);
    return v;
}

/* the fixture's labels: 0.0 for the first group, 1.0 for the second (codes as float64 labels) */
static void fam2c_labels(double *labels) {
    for (int i = 0; i < FAM2C_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
}

/* a classifier by name: fit on the labels, predict (labels), predict_proba (rows sum to 1), score (the accuracy of its
 * own predict: scikit-learn ClassifierMixin.score), n_features_in_, n_classes_, classes_; the digest into `digest` */
static void fam2c_classifier(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                             const double *numbers, const int64_t *integers, const char *const *texts,
                             int exact_fit, int has_decision, char *digest) {
    int64_t family = -1, state = 0;
    double labels[FAM2C_N], predicted[FAM2C_N], proba[FAM2C_N * 16], score = -1.0;
    fam2c_labels(labels);
    digest[0] = '\0';
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, &family, &state));
    if (state == 0) return;
    OK(fam2c_fit(family, state, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT, predicted, 1, MOJOLEARN_DTYPE_F64));
    int hits = 0, valid = 1;
    for (int i = 0; i < FAM2C_N; i++) {
        valid = valid && (predicted[i] == 0.0 || predicted[i] == 1.0);
        hits += predicted[i] == labels[i];
    }
    CHECK(valid, "%s.predict returned a value that is not a class label", est);
    /* the two groups lie 10 apart on every column: a fit grown to purity on them predicts its own rows exactly */
    if (exact_fit) CHECK(hits == FAM2C_N, "%s.predict on its training rows: %d of %d", est, hits, (int)FAM2C_N);
    int64_t pc = fam2c_cols(family, state, MOJOLEARN_OP_PREDICT_PROBA, est);
    CHECK(pc == 2, "%s.predict_proba width %lld (2 classes)", est, (long long)pc);
    OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT_PROBA, proba, pc, MOJOLEARN_DTYPE_F64));
    for (int i = 0; i < FAM2C_N; i++) {
        double sum = 0.0;
        for (int j = 0; j < pc; j++) {
            CHECK(isfinite(proba[i * pc + j]) && proba[i * pc + j] >= 0.0 && proba[i * pc + j] <= 1.0,
                  "%s.predict_proba[%d,%d] = %g", est, i, j, proba[i * pc + j]);
            sum += proba[i * pc + j];
        }
        CHECK(fabs(sum - 1.0) <= 1e-5, "%s.predict_proba row %d sums to %g", est, i, sum);
    }
    if (has_decision) {
        int64_t dc = fam2c_cols(family, state, MOJOLEARN_OP_DECISION, est);
        double decision[FAM2C_N * 16];
        OK(fam2c_apply(family, state, MOJOLEARN_OP_DECISION, decision, dc, MOJOLEARN_DTYPE_F64));
        for (int i = 0; i < FAM2C_N * dc; i++) CHECK(isfinite(decision[i]), "%s.decision_function[%d] = %g", est, i, decision[i]);
    }
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D,
                             MOJOLEARN_DTYPE_F32, labels, FAM2C_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, 0, NULL, 0, 0, 0, 0,
                             &score));
    /* a member may divide in float32 (gbdt/gbdt_member.mojo `_score`: Float32(hits) / Float32(rows)): equal to 1e-6 */
    CHECK(fabs(score - (double)hits / FAM2C_N) <= 1e-6, "%s.score %g (its predict matches %d of %d)", est, score, hits,
          (int)FAM2C_N);
    CHECK(fam2c_attr_i64(est, state, "n_features_in_") == FAM2C_D, "%s.n_features_in_", est);
    CHECK(fam2c_attr_i64(est, state, "n_classes_") == 2, "%s.n_classes_", est);
    double classes[2] = {-1.0, -1.0};
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, "classes_", classes, (int64_t)sizeof classes, -1, &r, &c, &t));
    CHECK(r == 1 && c == 2 && t == MOJOLEARN_DTYPE_F64 && classes[0] == 0.0 && classes[1] == 1.0,
          "%s.classes_ %lld x %lld dtype %lld [%g, %g]", est, (long long)r, (long long)c, (long long)t, classes[0],
          classes[1]);
    fam2c_digest(est, family, state, digest);
    OK(mojolearn_member_free(family, state));
}

/* a regressor by name: fit on y = the row number, predict (finite), n_features_in_; the digest into `digest`.
 * `leaf_means` (a tree or a forest grown to purity on the two groups, no boosting): every prediction is a mean of
 * training targets of one group, so it lies in the targets' range and every row of the first group predicts below
 * every row of the second. A boosted model (DART) is checked finite only. */
static void fam2c_regressor(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                            const double *numbers, const int64_t *integers, const char *const *texts, int leaf_means,
                            char *digest) {
    int64_t family = -1, state = 0;
    double values[FAM2C_N];
    digest[0] = '\0';
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, &family, &state));
    if (state == 0) return;
    OK(fam2c_fit(family, state, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32, 0));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT, values, 1, MOJOLEARN_DTYPE_F64));
    for (int i = 0; i < FAM2C_N; i++) CHECK(isfinite(values[i]), "%s.predict[%d] = %g", est, i, values[i]);
    if (leaf_means) {
        double low = -1e300, high = 1e300;
        for (int i = 0; i < FAM2C_N; i++) {
            CHECK(values[i] >= -1e-4 && values[i] <= (double)(FAM2C_N - 1) + 1e-4, "%s.predict[%d] = %g (targets 0 .. %d)",
                  est, i, values[i], (int)FAM2C_N - 1);
            if (MOJOLEARN_CONFORMANCE_Y_CODES[i] == 0 && values[i] > low) low = values[i];
            if (MOJOLEARN_CONFORMANCE_Y_CODES[i] == 1 && values[i] < high) high = values[i];
        }
        CHECK(low < high, "%s.predict: the first group's largest %g is not below the second group's smallest %g", est,
              low, high);
    }
    CHECK(fam2c_attr_i64(est, state, "n_features_in_") == FAM2C_D, "%s.n_features_in_", est);
    fam2c_digest(est, family, state, digest);
    OK(mojolearn_member_free(family, state));
}

/* one equal refit, on an identical library: the same digest (a function of the fit) */
static void fam2c_same(const char *est, const char *a, const char *b) {
    if (fam2c_column_mode != MOJOLEARN_MODE_IDENTICAL) return;
    CHECK(strcmp(a, b) == 0, "%s: two equal fits gave digests %s and %s", est, a, b);
}

static void fam2c_routes(void) {
    /* Gbdt routes on the CPU column only: a GPU library leaves it out until the GBDT validator pass (THE GBDT GPU
       GUARD, core/member_route_rows_fam2c.mojo) and serves it on no device */
    const int64_t families[5] = {MOJOLEARN_FAMILY_TREE, MOJOLEARN_FAMILY_EXTRA_TREES, MOJOLEARN_FAMILY_DART,
                                 MOJOLEARN_FAMILY_ISOLATION_FOREST, MOJOLEARN_FAMILY_GBDT};
    int routed = fam2c_column_device == MOJOLEARN_DEVICE_CPU ? 5 : 4;
    if (routed == 4) {
        int64_t devices = -1, modes = -1;
        REFUSED(mojolearn_member_route_check(MOJOLEARN_FAMILY_GBDT, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT),
                "Gbdt on a GPU column");
        OK(mojolearn_member_capabilities(MOJOLEARN_FAMILY_GBDT, 0, NULL, &devices, &modes));
        CHECK(devices == 0 && modes == 0, "Gbdt on a GPU column serves devices %lld modes %lld", (long long)devices,
              (long long)modes);
    }
    for (int f = 0; f < routed; f++) {
        OK(mojolearn_member_route_check(families[f], MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
        OK(mojolearn_member_route_check(families[f], fam2c_column_device, fam2c_column_mode));
        int64_t devices = -1, modes = -1;
        OK(mojolearn_member_capabilities(families[f], 0, NULL, &devices, &modes));
        CHECK(devices == ((int64_t)1 << fam2c_column_device), "family %lld devices mask %lld", (long long)families[f],
              (long long)devices);
        CHECK((modes & ((int64_t)1 << fam2c_column_mode)) != 0, "family %lld modes mask %lld", (long long)families[f],
              (long long)modes);
    }
}

static void fam2c_tree_cases(void) {
    char a[65], b[65];
    int64_t family = -1, state = 0;
    double labels[FAM2C_N];
    fam2c_labels(labels);
    /* DecisionTreeClassifier(max_depth=3) */
    {
        const char *k[1] = {"max_depth"};
        int64_t kk[1] = {MOJOLEARN_VALUE_INT}, ii[1] = {3};
        double nn[1] = {0};
        fam2c_classifier(MOJOLEARN_EST_DECISIONTREECLASSIFIER, 1, k, kk, nn, ii, NULL, 1, 0, a);
        fam2c_classifier(MOJOLEARN_EST_DECISIONTREECLASSIFIER, 1, k, kk, nn, ii, NULL, 1, 0, b);
        fam2c_same(MOJOLEARN_EST_DECISIONTREECLASSIFIER, a, b);
        /* max_leaf_nodes with splitter='best' (lane M-TREES: splitter='random' is served since pass 3, its cases are
           capi/tests/smoke_p3trees.h): refused by name at fit_xy, bindings/trees_public_forest_door.mojo:422-424
           `_rf_arguments` (core/schema/tree.json max_leaf_nodes unread_text) */
        const char *rk[1] = {"max_leaf_nodes"};
        int64_t rkk[1] = {MOJOLEARN_VALUE_INT};
        double rnn[1] = {0};
        int64_t rii[1] = {4};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREECLASSIFIER, 1, rk, rkk, rnn, rii, NULL, NULL, &family,
                                         &state));
        if (state) {
            REFUSED(fam2c_fit(family, state, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS),
                    "DecisionTreeClassifier(max_leaf_nodes=4).fit");
            EXPECT_TEXT("NotImplementedError: max_leaf_nodes with splitter='best' is not implemented: best-first growth "
                        "exists on the random splitter's builder (extratrees/, DEVIATIONS 466-469); pass "
                        "splitter='random'. Refused by name rather than accepted and ignored.");
            OK(mojolearn_member_free(family, state));
        }
    }
    /* DecisionTreeRegressor(max_depth=4) */
    {
        const char *k[1] = {"max_depth"};
        int64_t kk[1] = {MOJOLEARN_VALUE_INT}, ii[1] = {4};
        double nn[1] = {0};
        fam2c_regressor(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 1, k, kk, nn, ii, NULL, 1, a);
        fam2c_regressor(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 1, k, kk, nn, ii, NULL, 1, b);
        fam2c_same(MOJOLEARN_EST_DECISIONTREEREGRESSOR, a, b);
        /* criterion='poisson' on a y with a negative value: the deviance target check (core/trees_member_admit.mojo
           `trees_member_admit_targets`, the RandomForest words of core/forest_config_run.mojo:228) */
        const char *pk[1] = {"criterion"};
        int64_t pkk[1] = {MOJOLEARN_VALUE_TEXT};
        double pnn[1] = {0};
        const char *pt[1] = {"poisson"};
        float negative[FAM2C_N];
        memcpy(negative, MOJOLEARN_CONFORMANCE_Y, sizeof negative);
        negative[1] = -1.0f;
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 1, pk, pkk, pnn, NULL, pt, NULL, &family,
                                         &state));
        if (state) {
            REFUSED(fam2c_fit(family, state, negative, MOJOLEARN_DTYPE_F32, 0),
                    "DecisionTreeRegressor(criterion='poisson').fit on a negative y");
            EXPECT_TEXT("criterion='poisson' requires y >= 0 with a positive sum: PoissonGain returns -max() for a "
                        "non-positive label sum (objectives.cuh:251-253), which would fit a stump silently");
            OK(mojolearn_member_free(family, state));
        }
    }
}

static void fam2c_extra_trees_cases(void) {
    char a[65], b[65];
    int64_t family = -1, state = 0;
    double labels[FAM2C_N];
    fam2c_labels(labels);
    const char *k[2] = {"n_estimators", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {5, 0};
    double nn[2] = {0, 0};
    /* ExtraTreesClassifier(n_estimators=5, random_state=0): no bootstrap (the default), trees grown to purity */
    fam2c_classifier(MOJOLEARN_EST_EXTRATREESCLASSIFIER, 2, k, kk, nn, ii, NULL, 1, 0, a);
    fam2c_classifier(MOJOLEARN_EST_EXTRATREESCLASSIFIER, 2, k, kk, nn, ii, NULL, 1, 0, b);
    fam2c_same(MOJOLEARN_EST_EXTRATREESCLASSIFIER, a, b);
    {
        /* criterion='mse' is a regressor's: refused at fit in the classifier's words (extra_trees.json enum_text) */
        const char *ck[1] = {"criterion"};
        int64_t ckk[1] = {MOJOLEARN_VALUE_TEXT};
        double cnn[1] = {0};
        const char *ct[1] = {"mse"};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_EXTRATREESCLASSIFIER, 1, ck, ckk, cnn, NULL, ct, NULL, &family,
                                         &state));
        if (state) {
            REFUSED(fam2c_fit(family, state, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS),
                    "ExtraTreesClassifier(criterion='mse').fit");
            EXPECT_TEXT("NotImplementedError: criterion='mse' is not implemented; 'gini', 'entropy' and its alias "
                        "'log_loss' are.");
            OK(mojolearn_member_free(family, state));
        }
    }
    /* ExtraTreesRegressor(n_estimators=5, random_state=0) */
    fam2c_regressor(MOJOLEARN_EST_EXTRATREESREGRESSOR, 2, k, kk, nn, ii, NULL, 1, a);
    fam2c_regressor(MOJOLEARN_EST_EXTRATREESREGRESSOR, 2, k, kk, nn, ii, NULL, 1, b);
    fam2c_same(MOJOLEARN_EST_EXTRATREESREGRESSOR, a, b);
    {
        const char *jk[1] = {"n_jobs"};
        int64_t jkk[1] = {MOJOLEARN_VALUE_INT}, jii[1] = {2};
        double jnn[1] = {0};
        OK(mojolearn_estimator_new_named(MOJOLEARN_EST_EXTRATREESREGRESSOR, 1, jk, jkk, jnn, jii, NULL, NULL, &family,
                                         &state));
        if (state) {
            REFUSED(fam2c_fit(family, state, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32, 0),
                    "ExtraTreesRegressor(n_jobs=2).fit");
            EXPECT_TEXT("NotImplementedError: n_jobs is not implemented: there is no CPU thread pool here -- the fit "
                        "runs one host thread driving the GPU (device='gpu'). Refused by name rather than accepted and "
                        "ignored.");
            OK(mojolearn_member_free(family, state));
        }
    }
}

static void fam2c_iforest_case(void) {
    const char *est = MOJOLEARN_EST_ISOLATIONFOREST;
    const char *k[2] = {"n_estimators", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {10, 0};
    double nn[2] = {0, 0};
    char a[65], b[65];
    for (int round = 0; round < 2; round++) {
        int64_t family = -1, state = 0;
        int32_t fitted[FAM2C_N], labels[FAM2C_N];
        double scores[FAM2C_N], decision[FAM2C_N];
        OK(mojolearn_estimator_new_named(est, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
        if (state == 0) return;
        /* fit_predict: the training rows' labels written by the fit itself (isolation_forest.json fit_output PREDICT) */
        for (int i = 0; i < FAM2C_N; i++) fitted[i] = 0;
        OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, fitted,
                                FAM2C_N, 1, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(fam2c_apply(family, state, MOJOLEARN_OP_SCORE_SAMPLES, scores, 1, MOJOLEARN_DTYPE_F64));
        OK(fam2c_apply(family, state, MOJOLEARN_OP_DECISION, decision, 1, MOJOLEARN_DTYPE_F64));
        OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT, labels, 1, MOJOLEARN_DTYPE_I32));
        /* contamination='auto': offset_ is -0.5 (isolation_forest/estimator.mojo:255); max_samples='auto' resolves to
           min(256, n_samples) (isolation_forest/estimator.mojo:199) */
        double offset = fam2c_attr_f64(est, state, "offset_");
        CHECK(offset == -0.5, "IsolationForest.offset_ %g (contamination='auto': -0.5)", offset);
        double max_samples = fam2c_attr_f64(est, state, "max_samples_");
        CHECK(max_samples == (double)FAM2C_N, "IsolationForest.max_samples_ %g (min(256, %d))", max_samples, (int)FAM2C_N);
        CHECK(fam2c_attr_i64(est, state, "n_features_in_") == FAM2C_D, "IsolationForest.n_features_in_");
        for (int i = 0; i < FAM2C_N; i++) {
            /* scikit-learn's score_samples is minus the anomaly score, in [-1, 0); decision_function is score_samples
               - offset_; predict is -1 where decision_function < 0, else 1; fit_predict predicts the training rows */
            CHECK(isfinite(scores[i]) && scores[i] < 0.0 && scores[i] >= -1.0, "IsolationForest.score_samples[%d] = %g",
                  i, scores[i]);
            CHECK(fabs(decision[i] - (scores[i] - offset)) <= 1e-6, "IsolationForest.decision_function[%d] %g, "
                  "score_samples - offset_ %g", i, decision[i], scores[i] - offset);
            CHECK(labels[i] == (decision[i] < 0.0 ? -1 : 1), "IsolationForest.predict[%d] %d, decision %g", i,
                  (int)labels[i], decision[i]);
            CHECK(fitted[i] == labels[i], "IsolationForest.fit_predict[%d] %d, predict %d", i, (int)fitted[i],
                  (int)labels[i]);
        }
        fam2c_digest(est, family, state, round == 0 ? a : b);
        OK(mojolearn_member_free(family, state));
    }
    fam2c_same(est, a, b);
    /* contamination='bogus': refused at fit, before X is read (isolation_forest.json, the door's iforest_validate) */
    {
        int64_t family = -1, state = 0;
        const char *ck[1] = {"contamination"};
        int64_t ckk[1] = {MOJOLEARN_VALUE_TEXT};
        double cnn[1] = {0};
        const char *ct[1] = {"bogus"};
        OK(mojolearn_estimator_new_named(est, 1, ck, ckk, cnn, NULL, ct, NULL, &family, &state));
        if (state) {
            REFUSED(fam2c_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0), "IsolationForest(contamination='bogus').fit");
            EXPECT_TEXT("mojolearn IsolationForest: contamination must be 'auto' or a float in the range (0.0, 0.5], "
                        "got 'bogus'");
            OK(mojolearn_member_free(family, state));
        }
    }
}

static void fam2c_dart_cases(void) {
    char a[65], b[65];
    int64_t family = -1, state = 0;
    const char *k[2] = {"n_estimators", "min_child_samples"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {5, 2};
    double nn[2] = {0, 0};
    /* DARTRegressor(n_estimators=5, min_child_samples=2) */
    fam2c_regressor(MOJOLEARN_EST_DARTREGRESSOR, 2, k, kk, nn, ii, NULL, 0, a);
    fam2c_regressor(MOJOLEARN_EST_DARTREGRESSOR, 2, k, kk, nn, ii, NULL, 0, b);
    fam2c_same(MOJOLEARN_EST_DARTREGRESSOR, a, b);
    {
        /* learning_rate=0.0: refused at construction (dart.json min, the door's dart_construct) */
        const char *lk[1] = {"learning_rate"};
        int64_t lkk[1] = {MOJOLEARN_VALUE_FLOAT};
        double lnn[1] = {0.0};
        REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_DARTREGRESSOR, 1, lk, lkk, lnn, NULL, NULL, NULL, &family,
                                              &state), "DARTRegressor(learning_rate=0.0)");
        EXPECT_TEXT("learning_rate must be > 0");
    }
    /* DARTClassifier(n_estimators=5, min_child_samples=2): five boosted rounds need not fit every row, so predict is
       checked against score, not against the labels */
    fam2c_classifier(MOJOLEARN_EST_DARTCLASSIFIER, 2, k, kk, nn, ii, NULL, 0, 1, a);
    fam2c_classifier(MOJOLEARN_EST_DARTCLASSIFIER, 2, k, kk, nn, ii, NULL, 0, 1, b);
    fam2c_same(MOJOLEARN_EST_DARTCLASSIFIER, a, b);
    {
        /* drop_seed=-1: refused at construction in the door's words, which name random_state for every seed
           (bindings/trees_boost_constructor_native_pack.mojo:57, kept byte for byte) */
        const char *sk[1] = {"drop_seed"};
        int64_t skk[1] = {MOJOLEARN_VALUE_INT}, sii[1] = {-1};
        double snn[1] = {0};
        REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_DARTCLASSIFIER, 1, sk, skk, snn, sii, NULL, NULL, &family,
                                              &state), "DARTClassifier(drop_seed=-1)");
        EXPECT_TEXT("random_state must be None or a nonnegative int (a RandomState object is refused: draws come from "
                    "the lane's own counter RNG, xtrees/ops.mojo)");
    }
}

/* the GBDT estimators wait for the GBDT validator pass (core/schema/gbdt.json c_pending): refused by name first */
static void fam2c_gbdt_pending(void) {
    int64_t family = -1, state = 0;
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_GRADIENTBOOSTING, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                          &state), "GradientBoosting()");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: GradientBoosting is not served yet (its validator gbdt_store, "
                "parameter aliases and packer gbdt_config_words are the GBDT validator pass's)");
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_GRADIENTBOOSTINGCLASSIFIER, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                          &family, &state), "GradientBoostingClassifier()");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: GradientBoostingClassifier is not served yet (its validator "
                "gbdt_store, parameter aliases and packer gbdt_config_words are the GBDT validator pass's)");
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_GRADIENTBOOSTINGREGRESSOR, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                          &family, &state), "GradientBoostingRegressor()");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: GradientBoostingRegressor is not served yet (its validator "
                "gbdt_store, parameter aliases and packer gbdt_config_words are the GBDT validator pass's)");
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_ORDEREDRMSE, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                          &state), "OrderedRMSE()");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: OrderedRMSE is not served yet (its packer gbdt_config_words "
                "and the fit's required row permutation are the GBDT validator pass's)");
    REFUSED(mojolearn_estimator_new_named(MOJOLEARN_EST_EXPERIMENTALTWOLEVELFEATUREFREQ, 0, NULL, NULL, NULL, NULL, NULL,
                                          NULL, &family, &state), "ExperimentalTwoLevelFeatureFreq()");
    EXPECT_TEXT("NotImplementedError: mojolearn core C API: ExperimentalTwoLevelFeatureFreq is not served yet (its "
                "validator and packer gbdt_config_words are the GBDT validator pass's)");
}

static void smoke_fam2c(void) {
    int64_t vendor = -1;
    OK(mojolearn_core_column(&fam2c_column_device, &vendor, &fam2c_column_mode));
    fam2c_routes();
    fam2c_tree_cases();
    fam2c_extra_trees_cases();
    fam2c_iforest_case();
    fam2c_dart_cases();
    fam2c_gbdt_pending();
}
