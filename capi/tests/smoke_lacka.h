/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lacka.h: lane lack-a (2026-12-07, docs/plans/PYTHON_ADAPTER_PARITY.md rows of families A to M) through C.
 * Included by capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, last_error) and called as `smoke_lacka();` from
 * main (the wiring lane adds the include and the call: lack-a-RESULT.md WIRING W6).
 *
 * WHAT IT PROVES (every expectation is a property of the contract, no stored number):
 *   WEIGHTED SCORE   score(X, y, sample_weight) of RandomForestClassifier and GradientBoostingClassifier (score kind
 *                    member_or_accuracy: the member's own SCORE without weights, the core's weighted accuracy with
 *                    them) and of KMeans (its member's weighted score): all-one weights answer the unweighted score
 *                    (accuracy: exactly; KMeans: to float32 rounding); doubled weights answer the same accuracy.
 *   FIT LOOP         GradientBoostingClassifier.fit_loop_ after a C fit: two finite values, iterations >= 1,
 *                    milliseconds >= 0 (the member's fit-loop block, by name).
 *   PROFILE JITTER   Cholesky().profile_jitter() before any fit: one finite value >= 0 (the member's query).
 *   NAMES            LinearDiscriminantAnalysis.get_feature_names_out() after a two-class fit answers a RESULT (the
 *                    core's names form over _max_components).
 * Serial by nature (one small library load; the 12-row conformance fixture).
 */
#ifndef MOJOLEARN_SMOKE_LACKA_H
#define MOJOLEARN_SMOKE_LACKA_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LACKA_N MOJOLEARN_CONFORMANCE_ROWS
#define LACKA_D MOJOLEARN_CONFORMANCE_COLS

/* the method's query + 1 (the flags word of a call), 0 for a method without a query */
static int64_t lacka_flags(const char *est, const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method(est, method, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    return query >= 0 ? query + 1 : 0;
}

/* a classifier by name with integer settings, fitted on the fixture's two groups (labels as float64) */
static int64_t lacka_classifier(const char *est, int n, const char **keys, const int64_t *values, int64_t *family,
                                int64_t *state, const double *labels) {
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[4] = {0, 0, 0, 0};
    *state = 0;
    int64_t rc = mojolearn_estimator_new_named(est, n, keys, kinds, numbers, values, NULL, NULL, family, state);
    CHECK(rc == 0, "lack-a: %s(...) was refused: %s", est, last_error());
    if (rc != 0) return rc;
    rc = mojolearn_member_fit(*family, *state, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D, MOJOLEARN_DTYPE_F32,
                              labels, LACKA_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32,
                              MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    CHECK(rc == 0, "lack-a: %s.fit was refused: %s", est, last_error());
    return rc;
}

/* score(X, y[, sample_weight]) over the fixture; weights NULL: none */
static double lacka_score(int64_t family, int64_t state, const double *y, const float *weights) {
    double value = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D,
                             MOJOLEARN_DTYPE_F32, y, y ? LACKA_N : 0, y ? 1 : 0, MOJOLEARN_DTYPE_F64, weights,
                             weights ? LACKA_N : 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, 0, &value));
    return value;
}

static void lacka_weighted_accuracy(const char *est, int64_t family, int64_t state, const double *labels) {
    float ones[LACKA_N], twos[LACKA_N];
    for (int i = 0; i < LACKA_N; i++) {
        ones[i] = 1.0f;
        twos[i] = 2.0f;
    }
    double plain = lacka_score(family, state, labels, NULL);
    double one = lacka_score(family, state, labels, ones);
    double two = lacka_score(family, state, labels, twos);
    CHECK(isfinite(plain) && plain >= 0.0 && plain <= 1.0, "lack-a: %s.score = %g", est, plain);
    CHECK(one == plain, "lack-a: %s.score with all-one sample_weight %.17g, without %.17g", est, one, plain);
    CHECK(two == plain, "lack-a: %s.score with all-two sample_weight %.17g, without %.17g", est, two, plain);
}

static void smoke_lacka2(const double *labels);

static void smoke_lacka(void) {
    double labels[LACKA_N];
    for (int i = 0; i < LACKA_N; i++) labels[i] = (double)MOJOLEARN_CONFORMANCE_Y_CODES[i];

    /* RandomForestClassifier(n_estimators=5, random_state=3): weighted accuracy */
    {
        const char *keys[2] = {"n_estimators", "random_state"};
        int64_t values[2] = {5, 3};
        int64_t family = -1, state = 0;
        if (lacka_classifier("RandomForestClassifier", 2, keys, values, &family, &state, labels) == 0) {
            lacka_weighted_accuracy("RandomForestClassifier", family, state, labels);
        }
        if (state) OK(mojolearn_member_free(family, state));
    }

    /* GradientBoostingClassifier(n_estimators=4, random_state=3): weighted accuracy, fit_loop_ */
    {
        const char *keys[2] = {"n_estimators", "random_state"};
        int64_t values[2] = {4, 3};
        int64_t family = -1, state = 0;
        if (lacka_classifier("GradientBoostingClassifier", 2, keys, values, &family, &state, labels) == 0) {
            lacka_weighted_accuracy("GradientBoostingClassifier", family, state, labels);
            double loop[2] = {NAN, NAN};
            int64_t rows = 0, cols = 0, dtype = -1;
            OK(mojolearn_estimator_attribute("GradientBoostingClassifier", state, "fit_loop_", loop, sizeof loop,
                                             MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
            CHECK(rows * (cols > 0 ? cols : 1) == 2, "lack-a: fit_loop_ holds %lld x %lld values", (long long)rows,
                  (long long)cols);
            CHECK(isfinite(loop[0]) && loop[0] >= 1.0 && isfinite(loop[1]) && loop[1] >= 0.0,
                  "lack-a: GradientBoostingClassifier.fit_loop_ = (%g, %g)", loop[0], loop[1]);
        }
        if (state) OK(mojolearn_member_free(family, state));
    }

    /* KMeans(n_clusters=2, random_state=0): its member's weighted score */
    {
        const char *keys[2] = {"n_clusters", "random_state"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double numbers[2] = {0, 0};
        int64_t integers[2] = {2, 0};
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named("KMeans", 2, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
        if (state) {
            OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D, MOJOLEARN_DTYPE_F32,
                                    NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                    0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
            float ones[LACKA_N];
            for (int i = 0; i < LACKA_N; i++) ones[i] = 1.0f;
            double plain = lacka_score(family, state, NULL, NULL);
            double one = lacka_score(family, state, NULL, ones);
            CHECK(isfinite(plain) && plain <= 0.0, "lack-a: KMeans.score = %g (the opposite of an inertia)", plain);
            CHECK(fabs(one - plain) <= 1e-5 * (fabs(plain) + 1.0),
                  "lack-a: KMeans.score with all-one sample_weight %.9g, without %.9g", one, plain);
            OK(mojolearn_member_free(family, state));
        }
    }

    /* Cholesky().profile_jitter(), before any fit */
    {
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named("Cholesky", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
        if (state) {
            double ridge = NAN;
            /* no X, the value in *value (as smoke_p3trees.h's get_depth) */
            OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                           0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                           NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                           lacka_flags("Cholesky", "profile_jitter"), &ridge, NULL));
            CHECK(isfinite(ridge) && ridge >= 0.0, "lack-a: Cholesky.profile_jitter() = %g", ridge);
            OK(mojolearn_member_free(family, state));
        }
    }

    /* LinearDiscriminantAnalysis().get_feature_names_out(): a RESULT */
    {
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named("LinearDiscriminantAnalysis", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        if (state) {
            OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D, MOJOLEARN_DTYPE_F32,
                                    labels, LACKA_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32,
                                    MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                    NULL));
            int64_t result = 0;
            OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_NAMES, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                           0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                           NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL,
                                           &result));
            CHECK(result != 0, "lack-a: LinearDiscriminantAnalysis.get_feature_names_out kept no RESULT");
            if (result) OK(mojolearn_result_free(result));
            OK(mojolearn_member_free(family, state));
        }
    }
    smoke_lacka2(labels);
}

/* ---- lane lack-a2 (2026-12-07): model files, model_, kernel_ through C ----
 *   GBDT FILE   GradientBoosting(n_estimators=4, random_state=3) fitted on the fixture: model_ is ONE NUL-ended text;
 *               mojolearn_model_save names "mojolearn-gbdt-1"; the loaded state's predict has the same bytes.
 *   GP FILE     GaussianProcessRegressor() fitted on the fixture: "mojolearn-gp-1", the loaded predict the same bytes;
 *               kernel_ is a NEW state of class Product (the default ConstantKernel * RBF), freed by the caller.
 * Every expectation is a property of the contract (same bytes after a round trip), no stored number. */

/* the model file's bytes of a fitted state (two calls), its format tag checked; NULL when refused */
static unsigned char *lacka_save(int64_t family, int64_t state, const char *tag, int64_t *len) {
    *len = 0;
    int64_t rc = mojolearn_model_save(family, state, NULL, 0, len);
    CHECK(rc == 0 && *len > 22, "lack-a2: mojolearn_model_save sizing refused (%s): %s", tag, last_error());
    if (rc != 0 || *len <= 0) return NULL;
    unsigned char *bytes = malloc((size_t)*len);
    OK(mojolearn_model_save(family, state, bytes, *len, len));
    char got[64];
    int64_t tl = 0;
    OK(mojolearn_model_format(bytes, *len, got, (int64_t)sizeof got, &tl));
    CHECK(tl == (int64_t)strlen(tag) && !strncmp(got, tag, (size_t)tl), "lack-a2: the saved format is '%.*s', not %s",
          (int)tl, got, tag);
    return bytes;
}

/* predict of a fitted state over the fixture into dst (n float32 values) */
static void lacka_predict(int64_t family, int64_t state, float *dst) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, dst, LACKA_N, 1,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
}

/* save, load, predict: the loaded state answers the same bytes */
static void lacka_round(const char *est, const char *tag, int64_t family, int64_t state) {
    float before[LACKA_N], after[LACKA_N];
    memset(before, 0, sizeof before);
    memset(after, 0, sizeof after);
    lacka_predict(family, state, before);
    int64_t len = 0;
    unsigned char *bytes = lacka_save(family, state, tag, &len);
    if (!bytes) return;
    int64_t f2 = -1, s2 = 0;
    OK(mojolearn_model_load(bytes, len, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2));
    free(bytes);
    if (s2 == 0) return;
    lacka_predict(f2, s2, after);
    CHECK(!memcmp(before, after, sizeof before), "lack-a2: %s predicts other bytes after save and load", est);
    OK(mojolearn_member_free(f2, s2));
}

static void smoke_lacka2(const double *labels) {
    double y[LACKA_N];
    for (int i = 0; i < LACKA_N; i++) y[i] = labels[i];

    /* GradientBoosting: model_, mojolearn-gbdt-1 */
    {
        const char *keys[2] = {"n_estimators", "random_state"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double numbers[2] = {0, 0};
        int64_t integers[2] = {4, 3};
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named("GradientBoosting", 2, keys, kinds, numbers, integers, NULL, NULL, &family,
                                         &state));
        if (state) {
            OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D, MOJOLEARN_DTYPE_F32, y,
                                    LACKA_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                    0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
            static char text[1 << 20];
            int64_t rows = 0, cols = 0, dtype = -1;
            OK(mojolearn_estimator_attribute("GradientBoosting", state, "model_", text, (int64_t)sizeof text,
                                             MOJOLEARN_DTYPE_TEXT, &rows, &cols, &dtype));
            CHECK(dtype == MOJOLEARN_DTYPE_TEXT && cols > 1 && cols <= (int64_t)sizeof text && text[cols - 1] == 0 &&
                      (int64_t)strlen(text) == cols - 1,
                  "lack-a2: GradientBoosting.model_ is not one NUL-ended text (%lld bytes, dtype %lld)",
                  (long long)cols, (long long)dtype);
            lacka_round("GradientBoosting", "mojolearn-gbdt-1", family, state);
            OK(mojolearn_member_free(family, state));
        }
    }

    /* GaussianProcessRegressor: mojolearn-gp-1, kernel_ */
    {
        int64_t family = -1, state = 0;
        OK(mojolearn_estimator_new_named("GaussianProcessRegressor", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                         &state));
        if (state) {
            OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, LACKA_N, LACKA_D, MOJOLEARN_DTYPE_F32, y,
                                    LACKA_N, 1, MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                    0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
            int64_t result = 0, rows = 0, cols = 0, dtype = 0;
            int64_t handle[1] = {0}, handle_family[1] = {-1};
            OK(mojolearn_estimator_result(state, "kernel_", &result));
            if (result) {
                OK(mojolearn_result_get(result, "kernel_", handle, sizeof handle, MOJOLEARN_DTYPE_I64, &rows, &cols,
                                        &dtype));
                OK(mojolearn_result_get(result, "family", handle_family, sizeof handle_family, MOJOLEARN_DTYPE_I64,
                                        &rows, &cols, &dtype));
                OK(mojolearn_result_free(result));
            }
            if (handle[0] != 0) {
                char name[64];
                int64_t nl = 0;
                OK(mojolearn_estimator_class(handle[0], name, (int64_t)sizeof name, &nl));
                CHECK(nl == 7 && !strncmp(name, "Product", 7), "lack-a2: GaussianProcessRegressor.kernel_ is a %.*s",
                      (int)nl, name);
                OK(mojolearn_member_free(handle_family[0], handle[0]));
            }
            lacka_round("GaussianProcessRegressor", "mojolearn-gp-1", family, state);
            OK(mojolearn_member_free(family, state));
        }
    }
}

#endif /* MOJOLEARN_SMOKE_LACKA_H */
