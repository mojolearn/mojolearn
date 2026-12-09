/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3trees.h: THE TREE ROW OF PASS 3 FROM PLAIN C (lane M-TREES, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 7.1 row
 * M-TREES). Included by capi/tests/capi_smoke.c after its helpers (OK, CHECK, REFUSED, EXPECT_TEXT, last_error and the
 * conformance arrays of conformance.h; the include goes beside smoke_fam2c.h, before `int main`) and run as
 * `smoke_p3trees();` from main (WIRING LINES of ~/mojolearn-evidence/briefs-20261206/p3-m-trees-RESULT.md).
 *
 * (class_weight='balanced' against its row weights, splitter='random' against its inner ExtraTrees estimator and
 * criterion='mse', apply's leaf ids and predict_with_leaves' leaves, get_depth / get_n_leaves, RandomTreesEmbedding's
 * one-hot transform, apply, fit_transform and sparse_output, HostForest / ImportedTreeModel by name: member cases
 * csmoke_c.p3trees_* of capi/tests/member_cases_csmoke_c.json; lane csmoke2-c, 2026-12-09.) What stays here, every
 * expectation a property or the Python door's own rule (file:line beside each):
 *   3. staged_predict / predict_with_leaves (ExtraTreesClassifier): the last staged prefix equals predict_with_leaves'
 *      prediction (the mean over every tree, bindings/mojolearn/_forest_protocol.py): a slice of one output.
 *   5. fit_loop_ (ExtraTreesClassifier(n_estimators=3), RandomForestRegressor(n_estimators=5),
 *      IsolationForest(n_estimators=10)): (trees, ms >= 0), each word its own rule; inference_engine_ one of two texts
 *      (bindings/trees_public_forest_door.mojo `_engine`).
 *   6. DARTClassifier init_score_: one value for two classes (bindings/trees_public_dart_door.mojo:186).
 *   8. HostForest.from_file: a RandomForestClassifier / ExtraTreesRegressor file loads through mojolearn_model_load on
 *      the CPU (decision (k)) and predicts what the saved model predicts.
 */
#ifndef MOJOLEARN_SMOKE_P3TREES_H
#define MOJOLEARN_SMOKE_P3TREES_H

#define P3TREES_N MOJOLEARN_CONFORMANCE_ROWS
#define P3TREES_D MOJOLEARN_CONFORMANCE_COLS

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

/* staged_predict / predict_with_leaves of ExtraTreesClassifier(n_estimators=3, random_state=0) */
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
    int32_t leaves2[P3TREES_N * 3];
    float staged[P3TREES_N * 3 * 2], prediction[P3TREES_N * 2];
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

static void smoke_p3trees(void) {
    p3trees_auxiliary_case();
    p3trees_loop_case();
    p3trees_host_forest_one("RandomForestClassifier", 1);
    p3trees_host_forest_one("ExtraTreesRegressor", 0);
}

#endif
