/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3trees.h: THE TREE ROW OF PASS 3 FROM PLAIN C (lane M-TREES, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 7.1 row
 * M-TREES). Included by capi/tests/capi_smoke.c after its helpers (OK, CHECK, REFUSED, EXPECT_TEXT, last_error and the
 * conformance arrays of conformance.h; the include goes beside smoke_fam2c.h, before `int main`) and run as
 * `smoke_p3trees();` from main (WIRING LINES of ~/mojolearn-evidence/briefs-20261206/p3-m-trees-RESULT.md).
 *
 * Every expectation is a property or the Python door's own rule (file:line beside each), never an invented number:
 *   1. class_weight='balanced' (DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier): on labels of 4
 *      and 8 rows, scikit-learn's n / (k * count_c) gives the rows 1.5 and 0.75 (sklearn/utils/class_weight.py; the
 *      door's bindings/class_weight_rows_boundary_pack.mojo); a fit with class_weight='balanced' predicts the same
 *      probabilities as a fit given those row weights as sample_weight (the door's rule: the class rows ARE the fit's
 *      row weights, core/forest_class_weight.mojo), bit for bit.
 *   2. splitter='random' (DecisionTreeClassifier / DecisionTreeRegressor): the Python door fits ONE extremely
 *      randomized tree, an ExtraTrees estimator with n_estimators=1, bootstrap=False, max_features=1.0 for None, the
 *      tree's max_depth and random_state (bindings/trees_public_forest_door.mojo `forest_dt_random_inner` :1087): the
 *      random tree predicts exactly what that ExtraTrees estimator predicts. criterion='mse' on a random regressor is
 *      refused in the inner ExtraTreesRegressor's words.
 *   3. apply / staged_predict / predict_with_leaves (ExtraTreesClassifier): predict_with_leaves' leaves equal apply's;
 *      the last staged prefix equals predict_with_leaves' prediction (the mean over every tree,
 *      bindings/mojolearn/_forest_protocol.py); leaf ids are nonnegative.
 *   4. get_depth / get_n_leaves (DecisionTreeClassifier(max_depth=3)): 1 <= depth <= 3, 2 <= leaves <= 2 ** depth.
 *   5. fit_loop_ (RandomForestRegressor(n_estimators=5), IsolationForest(n_estimators=10)): (trees, ms >= 0);
 *      inference_engine_ 'sequential' on an identical library (bindings/trees_public_forest_door.mojo `_engine`).
 *   6. DARTClassifier init_score_: one value for two classes (bindings/trees_public_dart_door.mojo:186).
 *   7. RandomTreesEmbedding(n_estimators=4, max_depth=2, random_state=0): every transform row is one-hot per tree (its
 *      values 0 / 1 summing to n_trees_; the door's `rte_transform_run`), apply n x n_trees_.
 *      fit_transform (a RESULT, op FIT with fit_output TRANSFORM) equals the fit then transform.
 *   8. HostForest.from_file: a RandomForestClassifier / ExtraTreesRegressor file loads through mojolearn_model_load on
 *      the CPU (decision (k)) and predicts what the saved model predicts. HostForest and ImportedTreeModel BY NAME:
 *      refused at construction in their c_pending words (core/schema/trees_extra.json).
 */
#ifndef MOJOLEARN_SMOKE_P3TREES_H
#define MOJOLEARN_SMOKE_P3TREES_H

#define P3TREES_N MOJOLEARN_CONFORMANCE_ROWS
#define P3TREES_D MOJOLEARN_CONFORMANCE_COLS
#define P3TREES_MAXOUT 64

static int64_t p3trees_fit(int64_t family, int64_t state, const void *y, int64_t y_dtype, int64_t classes,
                           const float *weights) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, P3TREES_N, P3TREES_D, MOJOLEARN_DTYPE_F32,
                                y, y ? P3TREES_N : 0, y ? 1 : 0, y ? y_dtype : MOJOLEARN_DTYPE_F32, weights,
                                weights ? P3TREES_N : 0, MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                NULL, NULL, NULL, NULL);
}

/* op (with `query` + 1 in flags, 0: none) over the fixture's rows into dst (P3TREES_N x cols of dtype) */
static int64_t p3trees_call(int64_t family, int64_t state, int64_t op, int64_t query, void *dst, int64_t cols,
                            int64_t dtype) {
    return mojolearn_member_call(family, state, op, MOJOLEARN_CONFORMANCE_X, P3TREES_N, P3TREES_D, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, dst, P3TREES_N, cols, dtype, query >= 0 ? query + 1 : 0,
                                 NULL);
}

static int64_t p3trees_new1(const char *est, const char *key, int64_t kind, double number, int64_t integer,
                            const char *text, int64_t *family, int64_t *state) {
    const char *k[1] = {key};
    int64_t kk[1] = {kind}, ii[1] = {integer};
    double nn[1] = {number};
    const char *tt[1] = {text};
    return mojolearn_estimator_new_named(est, 1, k, kk, nn, ii, tt, NULL, family, state);
}

/* labels 0 for the first 4 rows and 1 for the other 8 (float64, MOJOLEARN_CLASSES_LABELS), and the 'balanced' row
 * weights scikit-learn gives them: 12 / (2 * 4) = 1.5 and 12 / (2 * 8) = 0.75 (exact in float32) */
static void p3trees_unbalanced(double *labels, float *weights) {
    for (int i = 0; i < P3TREES_N; i++) {
        labels[i] = i < 4 ? 0.0 : 1.0;
        weights[i] = i < 4 ? 1.5f : 0.75f;
    }
}

static void p3trees_balanced_case(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                                  const double *numbers, const int64_t *integers, const char *const *texts) {
    double labels[P3TREES_N], pa[P3TREES_N * 2], pb[P3TREES_N * 2];
    float weights[P3TREES_N];
    p3trees_unbalanced(labels, weights);
    int64_t family = -1, a = 0, b = 0;
    /* (1) class_weight='balanced' added to the keys */
    const char *k[8];
    int64_t kk[8], ii[8];
    double nn[8];
    const char *tt[8];
    for (int i = 0; i < n; i++) {
        k[i] = keys[i];
        kk[i] = kinds[i];
        nn[i] = numbers ? numbers[i] : 0.0;
        ii[i] = integers ? integers[i] : 0;
        tt[i] = texts ? texts[i] : NULL;
    }
    k[n] = "class_weight";
    kk[n] = MOJOLEARN_VALUE_TEXT;
    nn[n] = 0.0;
    ii[n] = 0;
    tt[n] = "balanced";
    OK(mojolearn_estimator_new_named(est, n + 1, k, kk, nn, ii, tt, NULL, &family, &a));
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, &family, &b));
    if (a == 0 || b == 0) return;
    OK(p3trees_fit(family, a, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, NULL));
    OK(p3trees_fit(family, b, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, weights));
    OK(p3trees_call(family, a, MOJOLEARN_OP_PREDICT_PROBA, -1, pa, 2, MOJOLEARN_DTYPE_F64));
    OK(p3trees_call(family, b, MOJOLEARN_OP_PREDICT_PROBA, -1, pb, 2, MOJOLEARN_DTYPE_F64));
    CHECK(memcmp(pa, pb, sizeof pa) == 0, "%s(class_weight='balanced') predicts as the fit given its row weights", est);
    /* (2) audit of lane M-TREES: with sample_weight 2.0 on every row the door multiplies, one float32 product a row
     * (bindings/trees_public_inputs_door.mojo `trees_weighted_rows` :395, LABEL_WEIGHTS_MULTIPLY): 2 * 1.5 = 3 and
     * 2 * 0.75 = 1.5, exact, so the fit equals one given 3.0 / 1.5 as sample_weight */
    float twos[P3TREES_N], products[P3TREES_N];
    for (int i = 0; i < P3TREES_N; i++) {
        twos[i] = 2.0f;
        products[i] = 2.0f * weights[i];
    }
    OK(p3trees_fit(family, a, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, twos));
    OK(p3trees_fit(family, b, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, products));
    OK(p3trees_call(family, a, MOJOLEARN_OP_PREDICT_PROBA, -1, pa, 2, MOJOLEARN_DTYPE_F64));
    OK(p3trees_call(family, b, MOJOLEARN_OP_PREDICT_PROBA, -1, pb, 2, MOJOLEARN_DTYPE_F64));
    CHECK(memcmp(pa, pb, sizeof pa) == 0,
          "%s(class_weight='balanced') with sample_weight predicts as the fit given their products", est);
    /* (3) audit of lane M-TREES: labels of 6 and 6 rows: every 'balanced' weight is 12 / (2 * 6) = 1, so the door hands
     * no class rows (`class_weight_rows_admitted` answers None): the RF layout fits unweighted, the ExtraTrees layout
     * on n ones (`trees_weighted_rows` with sample_weight None, bindings/member_tree_boundary_door.mojo :389-391) */
    int et = strncmp(est, "ExtraTrees", 10) == 0;
    float ones[P3TREES_N];
    for (int i = 0; i < P3TREES_N; i++) {
        labels[i] = i < P3TREES_N / 2 ? 0.0 : 1.0;
        ones[i] = 1.0f;
    }
    OK(p3trees_fit(family, a, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, NULL));
    OK(p3trees_fit(family, b, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, et ? ones : NULL));
    OK(p3trees_call(family, a, MOJOLEARN_OP_PREDICT_PROBA, -1, pa, 2, MOJOLEARN_DTYPE_F64));
    OK(p3trees_call(family, b, MOJOLEARN_OP_PREDICT_PROBA, -1, pb, 2, MOJOLEARN_DTYPE_F64));
    CHECK(memcmp(pa, pb, sizeof pa) == 0, "%s(class_weight='balanced') on balanced labels predicts as the door's "
          "all-one fit", est);
    OK(mojolearn_member_free(family, a));
    OK(mojolearn_member_free(family, b));
}

static void p3trees_random_case(void) {
    double labels[P3TREES_N], pa[P3TREES_N * 2], pb[P3TREES_N * 2];
    for (int i = 0; i < P3TREES_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
    int64_t tf = -1, ef = -1, t = 0, e = 0;
    /* DecisionTreeClassifier(splitter='random', max_depth=3, random_state=7) */
    const char *tk[3] = {"splitter", "max_depth", "random_state"};
    int64_t tkk[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, tii[3] = {0, 3, 7};
    double tnn[3] = {0, 0, 0};
    const char *ttt[3] = {"random", NULL, NULL};
    OK(mojolearn_estimator_new_named("DecisionTreeClassifier", 3, tk, tkk, tnn, tii, ttt, NULL, &tf, &t));
    /* its inner estimator: ExtraTreesClassifier(n_estimators=1, bootstrap=False, max_features=1.0, max_depth=3,
       random_state=7) (`forest_dt_random_inner`; bootstrap False is the ExtraTrees default) */
    const char *ek[4] = {"n_estimators", "max_features", "max_depth", "random_state"};
    int64_t ekk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    int64_t eii[4] = {1, 0, 3, 7};
    double enn[4] = {0, 1.0, 0, 0};
    OK(mojolearn_estimator_new_named("ExtraTreesClassifier", 4, ek, ekk, enn, eii, NULL, NULL, &ef, &e));
    if (t == 0 || e == 0) return;
    OK(p3trees_fit(tf, t, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, NULL));
    OK(p3trees_fit(ef, e, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, NULL));
    OK(p3trees_call(tf, t, MOJOLEARN_OP_PREDICT_PROBA, -1, pa, 2, MOJOLEARN_DTYPE_F64));
    OK(p3trees_call(ef, e, MOJOLEARN_OP_PREDICT_PROBA, -1, pb, 2, MOJOLEARN_DTYPE_F64));
    CHECK(memcmp(pa, pb, sizeof pa) == 0,
          "DecisionTreeClassifier(splitter='random') predicts as its inner one-tree ExtraTreesClassifier");
    OK(mojolearn_member_free(tf, t));
    OK(mojolearn_member_free(ef, e));
    /* DecisionTreeRegressor(splitter='random', criterion='mse'): the inner ExtraTreesRegressor refuses 'mse'
       (core/schema/extra_trees.json ExtraTreesRegressor criterion enum_text) */
    const char *mk[2] = {"splitter", "criterion"};
    int64_t mkk[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT}, mii[2] = {0, 0};
    double mnn[2] = {0, 0};
    const char *mtt[2] = {"random", "mse"};
    OK(mojolearn_estimator_new_named("DecisionTreeRegressor", 2, mk, mkk, mnn, mii, mtt, NULL, &tf, &t));
    if (t) {
        REFUSED(p3trees_fit(tf, t, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32, 0, NULL),
                "DecisionTreeRegressor(splitter='random', criterion='mse').fit");
        EXPECT_TEXT("NotImplementedError: criterion='mse' is not implemented; 'squared_error', 'poisson', 'gamma' and "
                    "'inverse_gaussian' are.");
        OK(mojolearn_member_free(tf, t));
    }
}

/* apply / staged_predict / predict_with_leaves of ExtraTreesClassifier(n_estimators=3, random_state=0) */
static void p3trees_auxiliary_case(void) {
    double labels[P3TREES_N];
    for (int i = 0; i < P3TREES_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
    int64_t family = -1, state = 0;
    const char *k[2] = {"n_estimators", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {3, 0};
    double nn[2] = {0, 0};
    OK(mojolearn_estimator_new_named("ExtraTreesClassifier", 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(p3trees_fit(family, state, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, NULL));
    int32_t leaves[P3TREES_N * 3], leaves2[P3TREES_N * 3];
    float staged[P3TREES_N * 3 * 2], prediction[P3TREES_N * 2];
    OK(p3trees_call(family, state, MOJOLEARN_OP_PREDICT, 76, leaves, 3, MOJOLEARN_DTYPE_I32));  /* apply */
    for (int i = 0; i < P3TREES_N * 3; i++) CHECK(leaves[i] >= 0, "ExtraTreesClassifier.apply[%d] = %d", i, leaves[i]);
    OK(p3trees_call(family, state, MOJOLEARN_OP_PREDICT, 77, staged, 6, MOJOLEARN_DTYPE_F32));  /* staged_predict */
    /* predict_with_leaves: two outputs (the prediction, the leaves) */
    void *dsts[2] = {prediction, leaves2};
    int64_t ranks[2] = {2, 2}, dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_I32};
    int64_t s0[2] = {P3TREES_N, 2}, s1[2] = {P3TREES_N, 3};
    const int64_t *shapes[2] = {s0, s1};
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, P3TREES_N, P3TREES_D,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, 78 + 1,
                                   NULL, NULL));
    CHECK(memcmp(leaves, leaves2, sizeof leaves) == 0, "predict_with_leaves' leaves equal apply's");
    for (int i = 0; i < P3TREES_N; i++)
        for (int j = 0; j < 2; j++)
            CHECK(fabsf(staged[i * 6 + 2 * 2 + j] - prediction[i * 2 + j]) <= 1e-6f,
                  "the last staged prefix [%d,%d] %g equals the prediction %g", i, j, staged[i * 6 + 4 + j],
                  prediction[i * 2 + j]);
    /* fit_loop_ and inference_engine_ */
    double loop[2] = {-1, -1};
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("ExtraTreesClassifier", state, "fit_loop_", loop, (int64_t)sizeof loop,
                                     MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(loop[0] == 3.0 && loop[1] >= 0.0, "ExtraTreesClassifier.fit_loop_ (%g, %g)", loop[0], loop[1]);
    char engine[32] = {0};
    OK(mojolearn_estimator_attribute("ExtraTreesClassifier", state, "inference_engine_", engine,
                                     (int64_t)sizeof engine - 1, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT && (strcmp(engine, "sequential") == 0 || strcmp(engine, "parallel_groves") == 0),
          "ExtraTreesClassifier.inference_engine_ %s (dtype %lld)", engine, (long long)t);
    OK(mojolearn_member_free(family, state));
}

static void p3trees_shape_case(void) {
    double labels[P3TREES_N], depth = -1.0, leaves = -1.0;
    for (int i = 0; i < P3TREES_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
    int64_t family = -1, state = 0;
    OK(p3trees_new1("DecisionTreeClassifier", "max_depth", MOJOLEARN_VALUE_INT, 0.0, 3, NULL, &family, &state));
    if (state == 0) return;
    OK(p3trees_fit(family, state, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, NULL));
    /* get_depth / get_n_leaves: no X, the value in *value (queries 79, 80) */
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                   NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 0, NULL, NULL, NULL, NULL, 79 + 1, &depth, NULL));
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                   NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   NULL, 0, NULL, NULL, NULL, NULL, 80 + 1, &leaves, NULL));
    CHECK(depth >= 1.0 && depth <= 3.0, "DecisionTreeClassifier(max_depth=3).get_depth %g", depth);
    CHECK(leaves >= 2.0 && leaves <= 8.0, "DecisionTreeClassifier(max_depth=3).get_n_leaves %g", leaves);
    OK(mojolearn_member_free(family, state));
}

static void p3trees_loop_case(void) {
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    double loop[2] = {-1, -1};
    /* RandomForestRegressor(n_estimators=5) */
    OK(p3trees_new1("RandomForestRegressor", "n_estimators", MOJOLEARN_VALUE_INT, 0.0, 5, NULL, &family, &state));
    if (state) {
        OK(p3trees_fit(family, state, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32, 0, NULL));
        OK(mojolearn_estimator_attribute("RandomForestRegressor", state, "fit_loop_", loop, (int64_t)sizeof loop,
                                         MOJOLEARN_DTYPE_F64, &r, &c, &t));
        CHECK(loop[0] == 5.0 && loop[1] >= 0.0, "RandomForestRegressor.fit_loop_ (%g, %g)", loop[0], loop[1]);
        OK(mojolearn_member_free(family, state));
    }
    /* IsolationForest(n_estimators=10): every fit records its loop (isolation_forest_member.mojo `_run`) */
    OK(p3trees_new1("IsolationForest", "n_estimators", MOJOLEARN_VALUE_INT, 0.0, 10, NULL, &family, &state));
    if (state) {
        OK(p3trees_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0, NULL));
        loop[0] = loop[1] = -1;
        OK(mojolearn_estimator_attribute("IsolationForest", state, "fit_loop_", loop, (int64_t)sizeof loop,
                                         MOJOLEARN_DTYPE_F64, &r, &c, &t));
        CHECK(loop[0] >= 1.0 && loop[1] >= 0.0, "IsolationForest.fit_loop_ (%g, %g)", loop[0], loop[1]);
        OK(mojolearn_member_free(family, state));
    }
    /* DARTClassifier(n_estimators=5, min_child_samples=2): init_score_ holds one value for two classes */
    const char *k[2] = {"n_estimators", "min_child_samples"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {5, 2};
    double nn[2] = {0, 0};
    double labels[P3TREES_N], init[4] = {NAN, NAN, NAN, NAN};
    for (int i = 0; i < P3TREES_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
    OK(mojolearn_estimator_new_named("DARTClassifier", 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    if (state) {
        OK(p3trees_fit(family, state, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS, NULL));
        OK(mojolearn_estimator_attribute("DARTClassifier", state, "init_score_", init, (int64_t)sizeof init,
                                         MOJOLEARN_DTYPE_F64, &r, &c, &t));
        CHECK(r * c == 1 && isfinite(init[0]), "DARTClassifier.init_score_ %lld x %lld (%g)", (long long)r,
              (long long)c, init[0]);
        OK(mojolearn_member_free(family, state));
    }
}

static void p3trees_embedding_case(void) {
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    const char *k[3] = {"n_estimators", "max_depth", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[3] = {4, 2, 0};
    double nn[3] = {0, 0, 0};
    OK(mojolearn_estimator_new_named("RandomTreesEmbedding", 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(p3trees_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0, NULL));
    int64_t width = -1, trees = -1;
    OK(mojolearn_estimator_attribute("RandomTreesEmbedding", state, "n_output_features_", &width, (int64_t)sizeof width,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    OK(mojolearn_estimator_attribute("RandomTreesEmbedding", state, "n_trees_", &trees, (int64_t)sizeof trees,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(trees == 4, "RandomTreesEmbedding.n_trees_ %lld", (long long)trees);
    CHECK(width >= trees && width <= 4 * trees, "RandomTreesEmbedding.n_output_features_ %lld (max_depth=2: at most 4 "
          "leaves a tree)", (long long)width);
    if (width < 1 || width > P3TREES_MAXOUT) {
        OK(mojolearn_member_free(family, state));
        return;
    }
    double out[P3TREES_N * P3TREES_MAXOUT];
    OK(p3trees_call(family, state, MOJOLEARN_OP_TRANSFORM, -1, out, width, MOJOLEARN_DTYPE_F64));
    for (int i = 0; i < P3TREES_N; i++) {
        double sum = 0.0;
        for (int j = 0; j < width; j++) {
            double v = out[i * width + j];
            CHECK(v == 0.0 || v == 1.0, "RandomTreesEmbedding.transform[%d,%d] = %g", i, j, v);
            sum += v;
        }
        CHECK(sum == (double)trees, "RandomTreesEmbedding.transform row %d sums to %g (one leaf a tree)", i, sum);
    }
    int32_t leaves[P3TREES_N * 4];
    OK(p3trees_call(family, state, MOJOLEARN_OP_PREDICT, 76, leaves, 4, MOJOLEARN_DTYPE_I32));  /* apply */
    for (int i = 0; i < P3TREES_N * 4; i++) CHECK(leaves[i] >= 0, "RandomTreesEmbedding.apply[%d] = %d", i, leaves[i]);
    /* fit_transform as a RESULT (ABI 10, audit-p3-m-trees SHARED NEED 2): op FIT with the flags' query field the
     * method's fit_output (MOJOLEARN_OP_TRANSFORM), no dst; the refit with the same random_state is the same forest,
     * so its `embedding` equals the transform above (bindings/trees_public_dart_door.mojo `_rte_fit` then
     * `_rte_transform` on the same X) */
    int64_t result = 0, er = 0, ec = 0, et = -1;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_FIT, MOJOLEARN_CONFORMANCE_X, P3TREES_N, P3TREES_D,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                   MOJOLEARN_OP_TRANSFORM, NULL, &result));
    if (result != 0) {
        double embedded[P3TREES_N * P3TREES_MAXOUT];
        OK(mojolearn_result_get(result, "embedding", embedded, (int64_t)sizeof embedded, MOJOLEARN_DTYPE_F64, &er, &ec,
                                &et));
        CHECK(er == P3TREES_N && ec == width, "RandomTreesEmbedding.fit_transform embedding %lld x %lld (want %d x %lld)",
              (long long)er, (long long)ec, P3TREES_N, (long long)width);
        if (er == P3TREES_N && ec == width)
            CHECK(memcmp(embedded, out, (size_t)(P3TREES_N * width) * sizeof(double)) == 0,
                  "RandomTreesEmbedding.fit_transform equals fit then transform");
        OK(mojolearn_result_free(result));
    } else {
        CHECK(0, "RandomTreesEmbedding.fit_transform kept no RESULT");
    }
    OK(mojolearn_member_free(family, state));
    /* sparse_output=True: refused by name at fit (bindings/trees_public_dart_door.mojo `_rte_validate` :294) */
    OK(p3trees_new1("RandomTreesEmbedding", "sparse_output", MOJOLEARN_VALUE_BOOL, 1.0, 1, NULL, &family, &state));
    if (state) {
        REFUSED(p3trees_fit(family, state, NULL, MOJOLEARN_DTYPE_F32, 0, NULL), "RandomTreesEmbedding(sparse_output=True)");
        EXPECT_TEXT("NotImplementedError: sparse_output=True is not implemented: the NumPy-free layer has no sparse "
                    "container; the dense one-hot is returned. Refused by name rather than accepted and ignored.");
        OK(mojolearn_member_free(family, state));
    }
}

/* HostForest.from_file from C (decision (k), capi/mojolearn_core.h mojolearn_model_load: "a forest file Python's
 * HostForest reads loads here as its RandomForest* / ExtraTrees* state on the CPU library"): the bytes a fitted
 * forest saves load on MOJOLEARN_DEVICE_CPU (HostForest predicts on the CPU) and predict what the saved model
 * predicts, bit for bit (Python's HostForest.predict / predict_proba: "the same values as the estimator's own",
 * bindings/mojolearn/_forest_host.py:208-223; identical mode: the same bits on every device) */
static void p3trees_host_forest_one(const char *est, int classifier) {
    int64_t family = -1, state = 0, family2 = -1, state2 = 0, length = 0;
    const char *k[2] = {"n_estimators", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {5, 0};
    double nn[2] = {0, 0};
    double labels[P3TREES_N];
    for (int i = 0; i < P3TREES_N; i++)
        labels[i] = classifier ? (double)MOJOLEARN_CONFORMANCE_Y_CODES[i] : (double)MOJOLEARN_CONFORMANCE_Y[i];
    OK(mojolearn_estimator_new_named(est, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(p3trees_fit(family, state, labels, MOJOLEARN_DTYPE_F64, classifier ? MOJOLEARN_CLASSES_LABELS : 0, NULL));
    OK(mojolearn_model_save(family, state, NULL, 0, &length));
    if (length <= 0) {
        CHECK(0, "%s: model_save sized %lld bytes", est, (long long)length);
        OK(mojolearn_member_free(family, state));
        return;
    }
    void *file = malloc((size_t)length);
    OK(mojolearn_model_save(family, state, file, length, &length));
    OK(mojolearn_model_load(file, length, MOJOLEARN_DEVICE_CPU, &family2, &state2));
    free(file);
    if (state2 != 0) {
        int64_t op = classifier ? MOJOLEARN_OP_PREDICT_PROBA : MOJOLEARN_OP_PREDICT;
        int64_t cols = classifier ? MOJOLEARN_CONFORMANCE_CLASSES : 1;
        double a[P3TREES_N * 2], b[P3TREES_N * 2];
        memset(a, 0, sizeof a);
        memset(b, 0, sizeof b);
        OK(p3trees_call(family, state, op, -1, a, cols, MOJOLEARN_DTYPE_F64));
        OK(p3trees_call(family2, state2, op, -1, b, cols, MOJOLEARN_DTYPE_F64));
        CHECK(memcmp(a, b, sizeof a) == 0, "%s loaded from its file on the CPU (HostForest.from_file) predicts as the "
              "saved model", est);
        OK(mojolearn_member_free(family2, state2));
    }
    OK(mojolearn_member_free(family, state));
}

static void p3trees_pending_case(void) {
    int64_t family = -1, state = 0;
    p3trees_host_forest_one("RandomForestClassifier", 1);
    p3trees_host_forest_one("ExtraTreesRegressor", 0);
    /* HostForest and ImportedTreeModel are served by name now (rt-classical: this asserted their stale "not served"
       refusals); made with no values they are refused in Python's words: HostForest's required estimator, and an
       ImportedTreeModel with no model text */
    REFUSED(mojolearn_estimator_new_named("HostForest", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state),
            "HostForest by name without its estimator");
    CHECK(strstr(last_error(), "missing 1 required positional argument: 'estimator'") != NULL,
          "HostForest refusal: %s", last_error());
    REFUSED(mojolearn_estimator_new_named("ImportedTreeModel", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state),
            "ImportedTreeModel by name without a model");
    CHECK(strstr(last_error(), "neither an XGBoost JSON model nor a LightGBM text model") != NULL,
          "ImportedTreeModel refusal: %s", last_error());
}

static void smoke_p3trees(void) {
    {
        const char *k[1] = {"max_depth"};
        int64_t kk[1] = {MOJOLEARN_VALUE_INT}, ii[1] = {3};
        double nn[1] = {0};
        p3trees_balanced_case("DecisionTreeClassifier", 1, k, kk, nn, ii, NULL);
    }
    {
        const char *k[2] = {"n_estimators", "random_state"};
        int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {5, 0};
        double nn[2] = {0, 0};
        p3trees_balanced_case("RandomForestClassifier", 2, k, kk, nn, ii, NULL);
        p3trees_balanced_case("ExtraTreesClassifier", 2, k, kk, nn, ii, NULL);
    }
    p3trees_random_case();
    p3trees_auxiliary_case();
    p3trees_shape_case();
    p3trees_loop_case();
    p3trees_embedding_case();
    p3trees_pending_case();
}

#endif
