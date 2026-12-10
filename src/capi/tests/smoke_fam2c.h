/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2c.h: THE TREE FAMILIES FROM PLAIN C (lane fam2-c, family wave pass 2, 2026-12-06). Included by
 * capi/tests/capi_smoke.c after its helpers (it uses OK, CHECK, last_error and the conformance arrays of
 * conformance.h; put the include just before `int main`), and run by `smoke_fam2c()` from main, after devices_case.
 *
 * Lane csmoke2-a (2026-12-09): the member checks moved to member_cases_csmoke_a.json as data (fam2c_*: every class's
 * fit, predicted labels, probability rows, scores of 1, n_features_in_ / n_classes_ / classes_ / offset_ /
 * max_samples_, finite and ranged outputs, fit_predict = predict, every refusal in its words, two equal fits one digest;
 * C recoverable at 830ccb6d3b). What stays here:
 *   - the C interface's route and capability entries: the four tree families route on this library's column and serve
 *     exactly its device;
 *   - checks waiting on a member case form (csmoke2-a RESULT, FORM NEEDED): DARTClassifier's score equal to the
 *     accuracy of its own predict (it need not fit every row); a tree / forest regressor's first group predicting below
 *     its second (one group's largest output below the other's smallest); IsolationForest's decision_function =
 *     score_samples - offset_ and predict = -1 where decision_function < 0, else 1 (arithmetic between outputs).
 */

#define FAM2C_N MOJOLEARN_CONFORMANCE_ROWS
#define FAM2C_D MOJOLEARN_CONFORMANCE_COLS

static int64_t fam2c_column_device = -1, fam2c_column_mode = -1;

static int64_t fam2c_fit(int64_t family, int64_t state, const void *y, int64_t y_dtype, int64_t classes) {
    return mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32,
                                y, y ? FAM2C_N : 0, y ? 1 : 0, y ? y_dtype : MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, classes, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* op over the fixture's rows into dst (FAM2C_N x cols of dtype) */
static int64_t fam2c_apply(int64_t family, int64_t state, int64_t op, void *dst, int64_t cols, int64_t dtype) {
    return mojolearn_member_call(family, state, op, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, 0, NULL, 0, 0, dst, FAM2C_N, cols, dtype, 0, NULL);
}

static double fam2c_attr_f64(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    double v = NAN;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r == 1 && c == 1, "%s.%s: %lld x %lld", est, name, (long long)r, (long long)c);
    return v;
}

static void fam2c_routes(void) {
    /* the four tree families of these rows, on either column (Gbdt moved to core/member_route_rows_p3gbdt.mojo with lane
       M-GBDT: routed on both columns, its cases in smoke_p3gbdt.h) */
    const int64_t families[4] = {MOJOLEARN_FAMILY_TREE, MOJOLEARN_FAMILY_EXTRA_TREES, MOJOLEARN_FAMILY_DART,
                                 MOJOLEARN_FAMILY_ISOLATION_FOREST};
    int routed = 4;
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

/* WAITING: DARTClassifier(n_estimators=5, min_child_samples=2): score = the accuracy of its own predict (a member may
   divide in float32: equal to 1e-6) */
static void fam2c_dart_classifier_score(void) {
    const char *est = MOJOLEARN_EST_DARTCLASSIFIER;
    const char *k[2] = {"n_estimators", "min_child_samples"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {5, 2};
    double nn[2] = {0, 0};
    int64_t family = -1, state = 0;
    double labels[FAM2C_N], predicted[FAM2C_N], score = -1.0;
    for (int i = 0; i < FAM2C_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];
    OK(mojolearn_estimator_new_named(est, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(fam2c_fit(family, state, labels, MOJOLEARN_DTYPE_F64, MOJOLEARN_CLASSES_LABELS));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT, predicted, 1, MOJOLEARN_DTYPE_F64));
    int hits = 0;
    for (int i = 0; i < FAM2C_N; i++) hits += predicted[i] == labels[i];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D,
                             MOJOLEARN_DTYPE_F32, labels, FAM2C_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, 0, NULL, 0, 0, 0, 0,
                             &score));
    CHECK(fabs(score - (double)hits / FAM2C_N) <= 1e-6, "%s.score %g (its predict matches %d of %d)", est, score, hits,
          (int)FAM2C_N);
    OK(mojolearn_member_free(family, state));
}

/* WAITING: a tree or a forest grown to purity on the two groups predicts a mean of one group's targets, so every row of
   the first group predicts below every row of the second */
static void fam2c_regressor_groups(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                                   const double *numbers, const int64_t *integers) {
    int64_t family = -1, state = 0;
    double values[FAM2C_N];
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(fam2c_fit(family, state, MOJOLEARN_CONFORMANCE_Y, MOJOLEARN_DTYPE_F32, 0));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT, values, 1, MOJOLEARN_DTYPE_F64));
    double low = -1e300, high = 1e300;
    for (int i = 0; i < FAM2C_N; i++) {
        if (MOJOLEARN_CONFORMANCE_Y_CODES[i] == 0 && values[i] > low) low = values[i];
        if (MOJOLEARN_CONFORMANCE_Y_CODES[i] == 1 && values[i] < high) high = values[i];
    }
    CHECK(low < high, "%s.predict: the first group's largest %g is not below the second group's smallest %g", est, low,
          high);
    OK(mojolearn_member_free(family, state));
}

/* WAITING: IsolationForest(n_estimators=10, random_state=0): decision_function is score_samples - offset_ (1e-6) and
   predict is -1 where decision_function < 0, else 1 */
static void fam2c_iforest_relations(void) {
    const char *est = MOJOLEARN_EST_ISOLATIONFOREST;
    const char *k[2] = {"n_estimators", "random_state"};
    int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, ii[2] = {10, 0};
    double nn[2] = {0, 0};
    int64_t family = -1, state = 0;
    int32_t fitted[FAM2C_N], labels[FAM2C_N];
    double scores[FAM2C_N], decision[FAM2C_N];
    OK(mojolearn_estimator_new_named(est, 2, k, kk, nn, ii, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, FAM2C_N, FAM2C_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                            MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, fitted,
                            FAM2C_N, 1, MOJOLEARN_DTYPE_I32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_SCORE_SAMPLES, scores, 1, MOJOLEARN_DTYPE_F64));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_DECISION, decision, 1, MOJOLEARN_DTYPE_F64));
    OK(fam2c_apply(family, state, MOJOLEARN_OP_PREDICT, labels, 1, MOJOLEARN_DTYPE_I32));
    double offset = fam2c_attr_f64(est, state, "offset_");
    for (int i = 0; i < FAM2C_N; i++) {
        CHECK(fabs(decision[i] - (scores[i] - offset)) <= 1e-6, "IsolationForest.decision_function[%d] %g, "
              "score_samples - offset_ %g", i, decision[i], scores[i] - offset);
        CHECK(labels[i] == (decision[i] < 0.0 ? -1 : 1), "IsolationForest.predict[%d] %d, decision %g", i,
              (int)labels[i], decision[i]);
    }
    OK(mojolearn_member_free(family, state));
}

static void smoke_fam2c(void) {
    int64_t vendor = -1;
    OK(mojolearn_core_column(&fam2c_column_device, &vendor, &fam2c_column_mode));
    fam2c_routes();
    const char *dk[1] = {"max_depth"};
    int64_t dkk[1] = {MOJOLEARN_VALUE_INT}, dii[1] = {4};
    double dnn[1] = {0};
    fam2c_regressor_groups(MOJOLEARN_EST_DECISIONTREEREGRESSOR, 1, dk, dkk, dnn, dii);
    const char *ek[2] = {"n_estimators", "random_state"};
    int64_t ekk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT}, eii[2] = {5, 0};
    double enn[2] = {0, 0};
    fam2c_regressor_groups(MOJOLEARN_EST_EXTRATREESREGRESSOR, 2, ek, ekk, enn, eii);
    fam2c_iforest_relations();
    fam2c_dart_classifier_score();
}
