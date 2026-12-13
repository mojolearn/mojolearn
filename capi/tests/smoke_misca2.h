/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_misca2.h: THE CONFORMAL CLASSES AND THE EXPLAINERS THROUGH C (lane misc-a2, 2026-12-07). Included by
 * capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as
 * `smoke_misca2();` from main, part "misca2" (WIRING W-SMOKE of ~/mojolearn-evidence/briefs-20261207/misc-a2-RESULT.md).
 *
 * Every expected value follows from the mathematics, none from Mojolearn:
 *   SplitConformalRegressor   fit on y = 2 x0 + 1 (six rows: the least-squares line is exact to float32), conformalize
 *                             on four rows 1, 2, 3, 4 above it: the intervals are the line -/+ 3, 4, 4 at the levels
 *                             0.5, 0.7, 0.9 (the ceil((m + 1) c)-th smallest score, the last clipped to the largest);
 *                             y_pred_intervals is rank 3, (6, 2, 3)
 *   TreeExplainer             a three-tree RandomForestRegressor: per row, the values plus expected_value equal the
 *                             forest's own prediction (exact TreeSHAP's additivity, to float32 rounding)
 *   KernelExplainer           a LinearRegression on two features, every coalition enumerated (nsamples 2): per row,
 *                             the values plus expected_value equal the model's prediction (the solve's efficiency)
 *   the door's words          a non-bool flag of predict_interval; a model that is no tree model for TreeExplainer
 */
#ifndef MOJOLEARN_SMOKE_MISCA2_H
#define MOJOLEARN_SMOKE_MISCA2_H

#include <math.h>
#include <string.h>

static const float MA2_X[12] = {0.0f, 0.0f, 1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f, 4.0f, 0.0f, 5.0f, 0.0f};
static const float MA2_Y[6] = {1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f};
static const float MA2_XC[8] = {0.0f, 0.0f, 1.0f, 0.0f, 2.0f, 0.0f, 3.0f, 0.0f};
static const float MA2_YC[4] = {2.0f, 5.0f, 8.0f, 11.0f};
/* two informative features for the explainers */
static const float MA2_XE[16] = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 5.0f, 5.0f, 5.0f, 6.0f, 6.0f, 5.0f, 6.0f, 6.0f};
static const float MA2_YE[8] = {0.0f, 1.0f, 1.0f, 2.0f, 10.0f, 11.0f, 11.0f, 12.0f};
static const double MA2_XE64[16] = {0, 0, 0, 1, 1, 0, 1, 1, 5, 5, 5, 6, 6, 5, 6, 6};

static int64_t ma2_plain(const char *name, int64_t n, const char **keys, const int64_t *ints, int64_t *family) {
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[4] = {0, 0, 0, 0};
    int64_t integers[4] = {0, 0, 0, 0};
    for (int64_t i = 0; i < n && i < 4; i++) {
        numbers[i] = (double)ints[i];
        integers[i] = ints[i];
    }
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL,
                                     n ? integers : NULL, NULL, NULL, family, &state));
    return state;
}

static void ma2_fit(int64_t family, int64_t state, const float *x, int64_t rows, int64_t cols, const float *y) {
    OK(mojolearn_member_fit(family, state, x, rows, cols, MOJOLEARN_DTYPE_F32, y, rows, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
}

/* an admit method (query q) with X (rows x cols) and, when y is not NULL, y (rows) as its array block and up to two
 * keywords: its RESULT (0 when refused) and rc */
static int64_t ma2_call(int64_t family, int64_t state, int64_t q, const float *x, int64_t rows, int64_t cols,
                        const float *y, int64_t n_kw, const char **kw, const int64_t *kinds, const double *numbers,
                        const int64_t *integers, int64_t *rc) {
    const void *arrays[2] = {x, y};
    int64_t ranks[2] = {2, 1};
    int64_t xshape[2] = {rows, cols};
    int64_t yshape[1] = {rows};
    const int64_t *shapes[2] = {xshape, yshape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t result = 0;
    *rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                      MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n_kw, n_kw ? kw : NULL,
                                      n_kw ? kinds : NULL, n_kw ? numbers : NULL, n_kw ? integers : NULL, NULL, NULL,
                                      NULL, y ? 2 : 1, NULL, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL,
                                      q + 1, NULL, &result);
    return result;
}

static void ma2_conformal(void) {
    int64_t lr_family = 0;
    int64_t lr = ma2_plain("LinearRegression", 0, NULL, NULL, &lr_family);
    const char *keys[3] = {"estimator", "confidence_level", "prefit"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_BOOL};
    double numbers[3] = {0, 0, 0};
    int64_t integers[3] = {lr, 3, 0};
    static const double levels[3] = {0.5, 0.7, 0.9};
    const double *tuples[3] = {NULL, levels, NULL};
    int64_t family = 0, scr = 0;
    OK(mojolearn_estimator_new_with_handles("SplitConformalRegressor", 3, keys, kinds, numbers, integers, NULL, tuples,
                                            NULL, &family, &scr));
    OK(mojolearn_member_free(lr_family, lr)); /* the conformal state holds its own copy */
    CHECK(family == MOJOLEARN_FAMILY_CONFORMAL, "SplitConformalRegressor's family is %lld", (long long)family);
    int64_t rc = 0;
    int64_t r = ma2_call(family, scr, 1, MA2_X, 6, 2, MA2_Y, 0, NULL, NULL, NULL, NULL, &rc);
    CHECK(rc == 0, "fit refused: %s", last_error());
    if (r > 0) mojolearn_result_free(r);
    r = ma2_call(family, scr, 2, MA2_XC, 4, 2, MA2_YC, 0, NULL, NULL, NULL, NULL, &rc);
    CHECK(rc == 0, "conformalize refused: %s", last_error());
    if (r > 0) mojolearn_result_free(r);
    r = ma2_call(family, scr, 3, MA2_X, 6, 2, NULL, 0, NULL, NULL, NULL, NULL, &rc);
    CHECK(rc == 0 && r > 0, "predict_interval refused: %s", last_error());
    if (rc == 0 && r > 0) {
        int64_t rank = 0, shape[8] = {0};
        OK(mojolearn_result_shape(r, "y_pred_intervals", &rank, shape));
        CHECK(rank == 3 && shape[0] == 6 && shape[1] == 2 && shape[2] == 3, "y_pred_intervals is (6, 2, 3), rank %lld",
              (long long)rank);
        double iv[36];
        int64_t rows = 0, cols = 0, dtype = 0;
        OK(mojolearn_result_get(r, "y_pred_intervals", iv, sizeof iv, MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
        static const double widths[3] = {3.0, 4.0, 4.0};
        for (int i = 0; i < 6; i++) {
            double line = 2.0 * i + 1.0;
            for (int l = 0; l < 3; l++) {
                CHECK(fabs(iv[i * 6 + l] - (line - widths[l])) < 1e-3 && fabs(iv[i * 6 + 3 + l] - (line + widths[l])) < 1e-3,
                      "row %d level %d is [%g, %g], not %g -/+ %g", i, l, iv[i * 6 + l], iv[i * 6 + 3 + l], line,
                      widths[l]);
            }
        }
        mojolearn_result_free(r);
    }
    /* the door's words for a flag that is no bool */
    const char *kw[1] = {"allow_infinite_bounds"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double kn[1] = {1};
    int64_t ki[1] = {1};
    r = ma2_call(family, scr, 3, MA2_X, 6, 2, NULL, 1, kw, kk, kn, ki, &rc);
    CHECK(rc != 0, "predict_interval(allow_infinite_bounds=1) was not refused");
    if (rc != 0) EXPECT_TEXT("TypeError: SplitConformalRegressor.predict_interval: allow_infinite_bounds must be True or False");
    if (r > 0) mojolearn_result_free(r);
    OK(mojolearn_member_free(family, scr));
}

/* sum over d values + expected value against the model's own prediction, per row */
static void ma2_additive(const char *what, const double *phi, int64_t n, int64_t d, double ev, const float *pred) {
    for (int64_t i = 0; i < n; i++) {
        double total = ev;
        for (int64_t j = 0; j < d; j++) total += phi[i * d + j];
        CHECK(fabs(total - (double)pred[i]) < 1e-3, "%s row %lld: values + expected_value = %g, prediction %g", what,
              (long long)i, total, (double)pred[i]);
    }
}

static void ma2_predict(int64_t family, int64_t state, const float *x, int64_t rows, int64_t cols, float *pred) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, x, rows, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, pred, rows, 1, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
}

static void ma2_explainer(const char *name, int64_t model_family, int64_t model, int64_t n_extra, const char *extra_key,
                          int64_t extra_value, int64_t q_values, const float *pred) {
    const char *keys[3] = {"model", "data", extra_key};
    int64_t kinds[3] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_INT};
    double numbers[3] = {0, 2, (double)extra_value};
    int64_t integers[3] = {model, 16, extra_value};
    const double *tuples[3] = {NULL, MA2_XE64, NULL};
    int64_t family = 0, ex = 0;
    OK(mojolearn_estimator_new_with_handles(name, 2 + n_extra, keys, kinds, numbers, integers, NULL, tuples, NULL,
                                            &family, &ex));
    (void)model_family;
    CHECK(family == MOJOLEARN_FAMILY_EXPLAIN, "%s's family is %lld", name, (long long)family);
    int64_t rc = 0;
    int64_t r = ma2_call(family, ex, q_values, MA2_XE, 8, 2, NULL, 0, NULL, NULL, NULL, NULL, &rc);
    CHECK(rc == 0 && r > 0, "%s.shap_values refused: %s", name, last_error());
    if (rc == 0 && r > 0) {
        double phi[16];
        int64_t rows = 0, cols = 0, dtype = 0;
        OK(mojolearn_result_get(r, "shap_values", phi, sizeof phi, MOJOLEARN_DTYPE_F64, &rows, &cols, &dtype));
        CHECK(rows == 8 && cols == 2, "%s.shap_values is (8, 2), got (%lld, %lld)", name, (long long)rows,
              (long long)cols);
        double ev[1] = {0};
        OK(mojolearn_estimator_attribute(name, ex, "expected_value", ev, sizeof ev, MOJOLEARN_DTYPE_F64, &rows, &cols,
                                         &dtype));
        ma2_additive(name, phi, 8, 2, ev[0], pred);
        mojolearn_result_free(r);
    }
    OK(mojolearn_member_free(family, ex));
}

static void ma2_explainers(void) {
    int64_t rf_family = 0;
    const char *rf_keys[2] = {"n_estimators", "random_state"};
    const int64_t rf_values[2] = {3, 0};
    int64_t rf = ma2_plain("RandomForestRegressor", 2, rf_keys, rf_values, &rf_family);
    ma2_fit(rf_family, rf, MA2_XE, 8, 2, MA2_YE);
    float pred[8];
    ma2_predict(rf_family, rf, MA2_XE, 8, 2, pred);
    ma2_explainer("TreeExplainer", rf_family, rf, 0, NULL, 0, 1, pred);
    OK(mojolearn_member_free(rf_family, rf));

    int64_t lr_family = 0;
    int64_t lr = ma2_plain("LinearRegression", 0, NULL, NULL, &lr_family);
    ma2_fit(lr_family, lr, MA2_XE, 8, 2, MA2_YE);
    ma2_predict(lr_family, lr, MA2_XE, 8, 2, pred);
    ma2_explainer("KernelExplainer", lr_family, lr, 1, "random_state", 0, 1, pred);
    OK(mojolearn_member_free(lr_family, lr));

    /* TreeExplainer over a model that is no tree model: the door's words */
    int64_t lr2_family = 0;
    int64_t lr2 = ma2_plain("LinearRegression", 0, NULL, NULL, &lr2_family);
    ma2_fit(lr2_family, lr2, MA2_XE, 8, 2, MA2_YE);
    const char *keys[2] = {"model", "data"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_ARRAY};
    double numbers[2] = {0, 2};
    int64_t integers[2] = {lr2, 16};
    const double *tuples[2] = {NULL, MA2_XE64};
    int64_t family = 0, ex = 0;
    REFUSED(mojolearn_estimator_new_with_handles("TreeExplainer", 2, keys, kinds, numbers, integers, NULL, tuples, NULL,
                                                 &family, &ex), "a linear model");
    EXPECT_TEXT("NotImplementedError: TreeExplainer requires a fitted built-in flat forest, decision tree or DART model");
    OK(mojolearn_member_free(lr2_family, lr2));
}

static void smoke_misca2(void) {
    ma2_conformal();
    ma2_explainers();
}

#endif
