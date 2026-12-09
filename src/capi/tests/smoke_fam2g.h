/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2g.h: THE NEURAL AND SEQUENCE FAMILIES FROM PLAIN C (lane fam2-g, 2026-12-06). Included by
 * capi/tests/capi_smoke.c just before main() (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT, last_error,
 * is_hex64, attr_i64 and column_mode, which devices_case sets), and called after column_conformance_case():
 *
 *     #include "smoke_fam2g.h"      (before int main)
 *     smoke_fam2g();                (after column_conformance_case(); in main)
 *
 * One case per estimator class the C path serves, made BY NAME with non-default parameters, fitted on the
 * conformance fixture (X 12 x 3 in two groups; y the row number; y codes 0 / 1) or, for the forecasters, on a
 * series this file builds (they fit y only). Expectations come from the Python door's words (the schema's texts,
 * cited) or are properties: shapes, finiteness, a score equal to the metric of its own predict, two fits with one
 * seed giving one digest (identical mode only: fast promises no identical bits). No number here is invented.
 *
 *   MLPRegressor     hidden_layer_sizes=4 (an int is (4,)), max_iter=5, random_state=0: predict finite; n_iter_ in
 *                    1..5 = fit_loop_[0]; loss_curve_ of n_iter_ epochs; n_features_in_ 3; the member's R^2 score =
 *                    R^2 of its own predict; solver='lbfgs' refused at fit (core/schema/mlp.json solver "refused").
 *   MLPClassifier    the same on the codes: predict codes in {0, 1}; predict_proba rows sum to 1; score (accuracy
 *                    composed through predict, spec C25) = the accuracy of its own predict; activation='softplus'
 *                    refused at fit (mlp.json activation enum_text).
 *   CNNClassifier    input_shape=(1, 1, 3), kernel_size=1, pool_size=1, max_iter=2: predict / predict_proba as
 *                    above; fit_loop_ two words; n_features_in_ 3; optimizer='rmsprop' refused at construction
 *                    (cnn.json optimizer enum_text).
 *   The six recurrent classes (LSTM / GRU / RNN Regressor and Classifier) are served since lane PASS2-WIRE (ABI 8:
 *                    X's step count in the flags of mojolearn_member_fit / _call, MOJOLEARN_X_STEPS): capi_smoke.c's
 *                    conformance replay fits each on the fixture as 12 sequences of 3 steps of one feature (defaults,
 *                    its refusal, the labels, the targets, the mode rule, two equal digests); no case of their own here.
 *   ARIMA            order (1, 0, 0), maxiter=200, on two series of 30 observations (series-major, y only):
 *                    batch_size_ 2, n_obs_ 30, complexity_ 3 (p 1 + intercept 1 + sigma2 1), params_ 2 x 3 finite;
 *                    the state's series block is still y after the caller overwrites its buffer (THE LIFETIME RULE);
 *                    predict() through mojolearn_member_call (no keyword: start 0, end n_obs) is series x n_obs and
 *                    finite, a dst of another width is refused in words (lane P3-M-FCST: forecast / predict with
 *                    their keywords are capi/tests/smoke_p3fcst.h's);
 *                    verbose=True refused at construction (forecast.json verbose refuse_text).
 *   AutoTheta        decomposition_type='additive', one series of 24: fits; model_ before a predict is refused in
 *                    Python's words ("'AutoTheta' object has no attribute 'model_'": it is set by predict; served:
 *                    smoke_p3fcst.h); decomposition_type='x' refused at construction (forecast_seq.json enum_text).
 *   Theta, OptimizedTheta, DynamicTheta, DynamicOptimizedTheta
 *                    decomposition_type='additive', the same series: each fits (family ForecastSeq), and two fits of
 *                    one series give one digest (identical mode); predict(h): smoke_p3fcst.h.
 *   ETS              damped=False (model 'AAN' undamped), the same series: fits; model='AMN' refused at
 *                    construction in sequence/forecast_seq_admit.mojo ets_spec_check's words.
 *   DampedETS        alpha=0.5, the same series: fits (family ForecastSeq).
 */
#ifndef MOJOLEARN_SMOKE_FAM2G_H
#define MOJOLEARN_SMOKE_FAM2G_H

enum { F2G_N = MOJOLEARN_CONFORMANCE_ROWS, F2G_D = MOJOLEARN_CONFORMANCE_COLS };

/* a fitted F64 scalar attribute, read as float64 */
static double fam2g_attr_f64(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    double v = NAN;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r == 1 && c == 1, "%s.%s: %lld x %lld", est, name, (long long)r, (long long)c);
    return v;
}

/* the element count of a fitted attribute (rows x cols, sized with dst NULL) */
static int64_t fam2g_attr_size(const char *est, int64_t state, const char *name) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
    return r * c;
}

/* the digest of a fitted state (identical mode only): 64 hex digits when served, "" when refused in words (lane
 * CAPI-STATE: capi_smoke.c `digest_or_refused`, as the estimator's conformance case says) */
static void fam2g_digest(int64_t family, int64_t state, const char *est, char *text) {
    (void)digest_or_refused(est, family, state, text);
}

/* R^2 of float32 predictions against float32 targets, in float64 (1 - SS_res / SS_tot) */
static double fam2g_r2(const float *y, const float *p, int n) {
    double mean = 0, res = 0, tot = 0;
    for (int i = 0; i < n; i++) mean += y[i];
    mean /= n;
    for (int i = 0; i < n; i++) {
        res += ((double)y[i] - p[i]) * ((double)y[i] - p[i]);
        tot += ((double)y[i] - mean) * ((double)y[i] - mean);
    }
    return 1.0 - res / tot;
}

/* fit an MLPRegressor(hidden_layer_sizes=4, max_iter=5, random_state=0) on the fixture */
static int64_t fam2g_mlp_regressor(int64_t *family) {
    const char *k[3] = {"hidden_layer_sizes", "max_iter", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {4, 5, 0};
    int64_t ii[3] = {4, 5, 0};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named("MLPRegressor", 3, k, kk, nn, ii, NULL, NULL, family, &state));
    OK(mojolearn_member_fit(*family, state, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_Y, F2G_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                            0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    return state;
}

static void fam2g_mlp_regressor_case(void) {
    int64_t family = -1;
    int64_t state = fam2g_mlp_regressor(&family);
    CHECK(family == MOJOLEARN_FAMILY_MLP, "MLPRegressor family %lld", (long long)family);
    float got[F2G_N];
    for (int i = 0; i < F2G_N; i++) got[i] = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, got, F2G_N, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    int finite = 1;
    for (int i = 0; i < F2G_N; i++) finite = finite && isfinite(got[i]);
    CHECK(finite, "MLPRegressor predict is not finite");
    double n_iter = fam2g_attr_f64("MLPRegressor", state, "n_iter_");
    CHECK(n_iter >= 1 && n_iter <= 5, "MLPRegressor n_iter_ %g (max_iter 5)", n_iter);
    CHECK(fam2g_attr_size("MLPRegressor", state, "loss_curve_") == (int64_t)n_iter, "MLPRegressor loss_curve_ size");
    CHECK(attr_i64("MLPRegressor", state, "n_features_in_") == F2G_D, "MLPRegressor n_features_in_");
    /* fit_loop_: (epochs, the loop's milliseconds), the Python door's tuple (mlp.json fit_loop_, float64 [2]) */
    double loop[2] = {-1, -1};
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("MLPRegressor", state, "fit_loop_", loop, (int64_t)sizeof loop, MOJOLEARN_DTYPE_F64,
                                     &r, &c, &t));
    CHECK(r * c == 2 && loop[0] == n_iter && loop[1] >= 0.0, "MLPRegressor fit_loop_ (%g, %g ms) (n_iter_ %g)", loop[0],
          loop[1], n_iter);
    /* the member's R^2 (the route's metrics entry) is the R^2 of its own predict */
    double value = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D,
                             MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y, F2G_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             NULL, 0, 0, 0, 0, &value));
    double want = fam2g_r2(MOJOLEARN_CONFORMANCE_Y, got, F2G_N);
    CHECK(fabs(value - want) <= 1e-4 * (1.0 + fabs(want)), "MLPRegressor score %g, R^2 of its predict %g", value, want);
    if (column_mode == MOJOLEARN_MODE_IDENTICAL) {
        int64_t family2 = -1;
        int64_t again = fam2g_mlp_regressor(&family2);
        char a[65], b[65];
        fam2g_digest(family, state, "MLPRegressor", a);
        fam2g_digest(family2, again, "MLPRegressor", b);
        CHECK(strcmp(a, b) == 0, "MLPRegressor: two fits of random_state=0 gave digests %s and %s", a, b);
        printf("capi_smoke: digest MLPRegressor %s\n", a);
        OK(mojolearn_member_free(family2, again));
    }
    OK(mojolearn_member_free(family, state));
    /* solver='lbfgs': checked at fit, in the door's words */
    const char *bk[1] = {"solver"};
    int64_t bkk[1] = {MOJOLEARN_VALUE_TEXT};
    double bnn[1] = {0};
    const char *bt[1] = {"lbfgs"};
    OK(mojolearn_estimator_new_named("MLPRegressor", 1, bk, bkk, bnn, NULL, bt, NULL, &family, &state));
    REFUSED(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D, MOJOLEARN_DTYPE_F32,
                                 MOJOLEARN_CONFORMANCE_Y, F2G_N, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0,
                                 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "MLPRegressor(solver='lbfgs').fit");
    EXPECT_TEXT("NotImplementedError: solver='lbfgs' is not implemented (adam and sgd are)");
    OK(mojolearn_member_free(family, state));
}

/* a fitted classifier's predict codes in {0, 1}, predict_proba rows summing to 1, and its score equal to the
 * accuracy of its own predict */
static void fam2g_classifier_checks(const char *est, int64_t family, int64_t state) {
    int32_t codes[F2G_N];
    float proba[F2G_N * 2];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, codes, F2G_N, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    int valid = 1;
    for (int i = 0; i < F2G_N; i++) valid = valid && (codes[i] == 0 || codes[i] == 1);
    CHECK(valid, "%s predict codes outside {0, 1}", est);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, proba, F2G_N, 2, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < F2G_N; i++)
        CHECK(fabs((double)proba[2 * i] + proba[2 * i + 1] - 1.0) <= 1e-5, "%s predict_proba row %d sums to %g", est, i,
              (double)proba[2 * i] + proba[2 * i + 1]);
    CHECK(attr_i64(est, state, "n_features_in_") == F2G_D, "%s n_features_in_", est);
}

static void fam2g_mlp_classifier_case(void) {
    const char *k[3] = {"hidden_layer_sizes", "max_iter", "random_state"};
    int64_t kk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double nn[3] = {4, 5, 0};
    int64_t ii[3] = {4, 5, 0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("MLPClassifier", 3, k, kk, nn, ii, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_Y_CODES, F2G_N, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_CLASSES, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    fam2g_classifier_checks("MLPClassifier", family, state);
    /* score: accuracy composed through predict (core/schema/mlp.json "score": "accuracy", spec C25) */
    int32_t codes[F2G_N];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, codes, F2G_N, 1, MOJOLEARN_DTYPE_I32, 0, NULL));
    int hits = 0;
    for (int i = 0; i < F2G_N; i++) hits += codes[i] == MOJOLEARN_CONFORMANCE_Y_CODES[i];
    double value = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D,
                             MOJOLEARN_DTYPE_F32, MOJOLEARN_CONFORMANCE_Y_CODES, F2G_N, 1, MOJOLEARN_DTYPE_I32, NULL, 0, 0,
                             NULL, 0, 0, 0, 0, &value));
    CHECK(fabs(value - (double)hits / F2G_N) <= 1e-12, "MLPClassifier score %g, accuracy of its predict %g", value,
          (double)hits / F2G_N);
    OK(mojolearn_member_free(family, state));
    /* activation='softplus': checked at fit, in the door's words */
    const char *bk[1] = {"activation"};
    int64_t bkk[1] = {MOJOLEARN_VALUE_TEXT};
    double bnn[1] = {0};
    const char *bt[1] = {"softplus"};
    OK(mojolearn_estimator_new_named("MLPClassifier", 1, bk, bkk, bnn, NULL, bt, NULL, &family, &state));
    REFUSED(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D, MOJOLEARN_DTYPE_F32,
                                 MOJOLEARN_CONFORMANCE_Y_CODES, F2G_N, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                 MOJOLEARN_CONFORMANCE_CLASSES, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "MLPClassifier(activation='softplus').fit");
    EXPECT_TEXT("activation must be one of ['identity', 'logistic', 'relu', 'tanh']");
    OK(mojolearn_member_free(family, state));
}

static void fam2g_cnn_case(void) {
    const char *k[5] = {"input_shape", "kernel_size", "pool_size", "max_iter", "random_state"};
    int64_t kk[5] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                     MOJOLEARN_VALUE_INT};
    double nn[5] = {0, 1, 1, 2, 0};
    int64_t ii[5] = {3, 1, 1, 2, 0};
    const double shape[3] = {1, 1, 3};
    const double *tt[5] = {shape, NULL, NULL, NULL, NULL};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("CNNClassifier", 5, k, kk, nn, ii, NULL, tt, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_CNN, "CNNClassifier family %lld", (long long)family);
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_Y_CODES, F2G_N, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_CLASSES, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    fam2g_classifier_checks("CNNClassifier", family, state);
    CHECK(fam2g_attr_size("CNNClassifier", state, "fit_loop_") == 2, "CNNClassifier fit_loop_ is two words");
    CHECK(fam2g_attr_size("CNNClassifier", state, "loss_curve_") == 2, "CNNClassifier loss_curve_ of max_iter 2");
    OK(mojolearn_member_free(family, state));
    /* optimizer='rmsprop': refused at construction, as the Python constructor refuses it */
    const char *bk[2] = {"input_shape", "optimizer"};
    int64_t bkk[2] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_TEXT};
    double bnn[2] = {0, 0};
    int64_t bii[2] = {3, 0};
    const char *bt[2] = {NULL, "rmsprop"};
    const double *btt[2] = {shape, NULL};
    REFUSED(mojolearn_estimator_new_named("CNNClassifier", 2, bk, bkk, bnn, bii, bt, btt, &family, &state),
            "CNNClassifier(optimizer='rmsprop')");
    EXPECT_TEXT("ValueError: optimizer must be sgd, adam or adamw");
}

static void fam2g_arima_case(void) {
    enum { S = 2, T = 30 };
    float y[S * T];
    for (int s = 0; s < S; s++) {
        float prev = 0.0f;
        for (int t = 0; t < T; t++) {
            prev = 0.5f * prev + (float)sin(0.7 * t + s);
            y[s * T + t] = prev;
        }
    }
    int64_t family = -1, state = 0;
    /* maxiter=200: a non-default setting (forecast.json maxiter, word 10) */
    const char *ak[1] = {"maxiter"};
    int64_t akk[1] = {MOJOLEARN_VALUE_INT};
    double ann[1] = {200};
    int64_t aii[1] = {200};
    OK(mojolearn_estimator_new_named("ARIMA", 1, ak, akk, ann, aii, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST, "ARIMA family %lld", (long long)family);
    /* a forecaster fits y only: series x observations (core/schema/forecast.json fit "y:F32[s,o]") */
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, S, T, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    CHECK(fam2g_attr_f64("ARIMA", state, "batch_size_") == S, "ARIMA batch_size_");
    CHECK(fam2g_attr_f64("ARIMA", state, "n_obs_") == T, "ARIMA n_obs_");
    CHECK(fam2g_attr_f64("ARIMA", state, "complexity_") == 3, "ARIMA complexity_ (p 1 + intercept 1 + sigma2 1)");
    float params[S * 3];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("ARIMA", state, "params_", params, (int64_t)sizeof params, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    CHECK(r == S && c == 3, "ARIMA params_ %lld x %lld", (long long)r, (long long)c);
    int finite = 1;
    for (int i = 0; i < S * 3; i++) finite = finite && isfinite(params[i]);
    CHECK(finite, "ARIMA params_ is not finite");
    /* the state owns its copy of y (THE LIFETIME RULE: the series-major fit borrowed it, the core's door had it
     * copied right after the fit): overwrite the caller's y; the exported series block (index 1) is still y */
    float kept[S * T], series[S * T];
    memcpy(kept, y, sizeof kept);
    for (int i = 0; i < S * T; i++) y[i] = NAN;
    int64_t er = 0, ec = 0, et = -1, ename = 0, ecount = 0;
    OK(mojolearn_member_export(family, state, 1, MOJOLEARN_BLOCK_BY_INDEX, series, (int64_t)sizeof series, &er, &ec, &et,
                               &ename, &ecount));
    CHECK(er == S && ec == T && memcmp(series, kept, sizeof kept) == 0,
          "ARIMA series block (%lld x %lld) is not the fitted y after the caller's buffer changed", (long long)er,
          (long long)ec);
    if (column_mode == MOJOLEARN_MODE_IDENTICAL) {
        char a[65];
        fam2g_digest(family, state, "ARIMA", a);
        printf("capi_smoke: digest ARIMA %s\n", a);
    }
    /* predict() through the ABI 8 call (no keyword: start 0, end n_obs; lane P3-M-FCST serves forecast / predict with
     * their keywords, capi/tests/smoke_p3fcst.h): series x n_obs, finite for d + s D = 0 (bindings/mojolearn/
     * _arima_impl.py:572); a dst that is not series x n_obs is refused in words */
    float out[S * T];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             0, out, S, T, MOJOLEARN_DTYPE_F32, 0, NULL));
    finite = 1;
    for (int i = 0; i < S * T; i++) finite = finite && isfinite(out[i]);
    CHECK(finite, "ARIMA predict() is not finite");
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                  NULL, 0, 0, out, S, 3, MOJOLEARN_DTYPE_F32, 0, NULL), "ARIMA predict() into S x 3");
    EXPECT_TEXT("ValueError: ARIMA.predict writes series x (end - start) = 2 x 30 values; the output buffer is 2 x 3");
    OK(mojolearn_member_free(family, state));
    /* verbose=True: refused at construction (forecast.json verbose refuse_text) */
    const char *bk[1] = {"verbose"};
    int64_t bkk[1] = {MOJOLEARN_VALUE_BOOL};
    double bnn[1] = {1};
    REFUSED(mojolearn_estimator_new_named("ARIMA", 1, bk, bkk, bnn, NULL, NULL, NULL, &family, &state), "ARIMA(verbose=True)");
    EXPECT_TEXT("NotImplementedError: mojolearn ARIMA: verbose is refused; this implementation prints no log lines");
}

static void fam2g_forecast_seq_case(void) {
    enum { T = 24 };
    float y[T];
    for (int t = 0; t < T; t++) y[t] = 10.0f + (float)sin(0.5 * t) + 0.1f * (float)t;
    int64_t family = -1, state = 0;
    /* decomposition_type='additive': a non-default setting of every theta class (forecast_seq.json, word 3) */
    const char *dk[1] = {"decomposition_type"};
    int64_t dkk[1] = {MOJOLEARN_VALUE_TEXT};
    double dnn[1] = {0};
    const char *dt[1] = {"additive"};
    /* AutoTheta: fits one series; model_ is set by predict(h) (lane P3-M-FCST: served, capi/tests/smoke_p3fcst.h), so
     * before a predict it is refused in the member's words */
    OK(mojolearn_estimator_new_named("AutoTheta", 1, dk, dkk, dnn, NULL, dt, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_SEQ, "AutoTheta family %lld", (long long)family);
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, T, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t r = 0, c = 0, t = -1;
    REFUSED(mojolearn_estimator_attribute("AutoTheta", state, "model_", NULL, 0, -1, &r, &c, &t), "AutoTheta.model_");
    EXPECT_TEXT("AttributeError: 'AutoTheta' object has no attribute 'model_'");
    OK(mojolearn_member_free(family, state));
    const char *bk[1] = {"decomposition_type"};
    int64_t bkk[1] = {MOJOLEARN_VALUE_TEXT};
    double bnn[1] = {0};
    const char *bt[1] = {"x"};
    REFUSED(mojolearn_estimator_new_named("AutoTheta", 1, bk, bkk, bnn, NULL, bt, NULL, &family, &state),
            "AutoTheta(decomposition_type='x')");
    EXPECT_TEXT("ValueError: decomposition_type must be 'multiplicative' or 'additive'");
    /* the four fixed theta models: each fits (family ForecastSeq); two fits of one series give one digest */
    const char *thetas[4] = {"Theta", "OptimizedTheta", "DynamicTheta", "DynamicOptimizedTheta"};
    for (int m = 0; m < 4; m++) {
        int64_t again = 0, family2 = -1;
        OK(mojolearn_estimator_new_named(thetas[m], 1, dk, dkk, dnn, NULL, dt, NULL, &family, &state));
        CHECK(family == MOJOLEARN_FAMILY_FORECAST_SEQ, "%s family %lld", thetas[m], (long long)family);
        OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, T, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        if (column_mode == MOJOLEARN_MODE_IDENTICAL) {
            char a[65], b[65];
            OK(mojolearn_estimator_new_named(thetas[m], 1, dk, dkk, dnn, NULL, dt, NULL, &family2, &again));
            OK(mojolearn_member_fit(family2, again, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, T, MOJOLEARN_DTYPE_F32, NULL,
                                    0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
            fam2g_digest(family, state, thetas[m], a);
            fam2g_digest(family2, again, thetas[m], b);
            CHECK(strcmp(a, b) == 0, "%s: two fits of one series gave digests %s and %s", thetas[m], a, b);
            OK(mojolearn_member_free(family2, again));
        }
        OK(mojolearn_member_free(family, state));
    }
    /* ETS(damped=False): model 'AAN' undamped, fits one series; model='AMN' refused at construction */
    const char *ek[1] = {"damped"};
    int64_t ekk[1] = {MOJOLEARN_VALUE_BOOL};
    double enn[1] = {0};
    OK(mojolearn_estimator_new_named("ETS", 1, ek, ekk, enn, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_SEQ, "ETS family %lld", (long long)family);
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, T, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_free(family, state));
    const char *mk[1] = {"model"};
    const char *mt[1] = {"AMN"};
    REFUSED(mojolearn_estimator_new_named("ETS", 1, mk, bkk, bnn, NULL, mt, NULL, &family, &state), "ETS(model='AMN')");
    EXPECT_TEXT("NotImplementedError: ETS: multiplicative trend is not implemented");
    /* DampedETS(alpha=0.5): fits one series */
    const char *hk[1] = {"alpha"};
    int64_t hkk[1] = {MOJOLEARN_VALUE_FLOAT};
    double hnn[1] = {0.5};
    OK(mojolearn_estimator_new_named("DampedETS", 1, hk, hkk, hnn, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_SEQ, "DampedETS family %lld", (long long)family);
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, T, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_member_free(family, state));
}

static void smoke_fam2g(void) {
    fam2g_mlp_regressor_case();
    fam2g_mlp_classifier_case();
    fam2g_cnn_case();
    fam2g_arima_case();
    fam2g_forecast_seq_case();
}

#endif /* MOJOLEARN_SMOKE_FAM2G_H */
