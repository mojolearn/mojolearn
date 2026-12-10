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
 *
 * Lane csmoke2-a (2026-12-09): the checks the member case form expresses moved to member_cases_csmoke_a.json
 * (fam2g_*: the MLP / CNN fits' outputs, attributes, twin digest and every construction / fit refusal; C recoverable
 * at 830ccb6d3b). Here stay the family codes (C interface), ARIMA's lifetime rule and buffer-too-small refusal (C
 * interface), the relations between outputs (score = metric of its own predict, loss_curve_ / fit_loop_ against
 * n_iter_), and the forecasters' fits on series built by sin() (FORM NEEDED: a fill rule, the inputs are computed).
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

/* KEPT (C interface): the family code of the new entry. WAITING (FORM NEEDED, relations between outputs):
   loss_curve_ of n_iter_ epochs, fit_loop_ = (n_iter_, ms >= 0), the member's R^2 score = R^2 of its own predict.
   (predict finite, n_iter_ in 1 .. 5, n_features_in_, the twin digest and solver='lbfgs': member cases
   fam2g_mlp_regressor*, lane csmoke2-a) */
static void fam2g_mlp_regressor_case(void) {
    int64_t family = -1;
    int64_t state = fam2g_mlp_regressor(&family);
    CHECK(family == MOJOLEARN_FAMILY_MLP, "MLPRegressor family %lld", (long long)family);
    float got[F2G_N];
    for (int i = 0; i < F2G_N; i++) got[i] = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, F2G_N, F2G_D,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, got, F2G_N, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    double n_iter = fam2g_attr_f64("MLPRegressor", state, "n_iter_");
    CHECK(fam2g_attr_size("MLPRegressor", state, "loss_curve_") == (int64_t)n_iter, "MLPRegressor loss_curve_ size");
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
    OK(mojolearn_member_free(family, state));
}

/* WAITING: MLPClassifier's score (accuracy composed through predict) = the accuracy of its own predict. (Its codes,
   probability rows, n_features_in_ and activation='softplus': member cases fam2g_mlp_classifier*) */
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
}

/* KEPT (C interface): CNNClassifier's family code. (Its codes, probability rows, n_features_in_, fit_loop_ /
   loss_curve_ sizes and optimizer='rmsprop': member cases fam2g_cnn*) */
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
    if (state != 0) OK(mojolearn_member_free(family, state));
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
    /* (verbose=True refused at construction: member case fam2g_arima_verbose) */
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
    /* (decomposition_type='x' refused at construction: member case fam2g_autotheta_decomposition_type_x) */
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
    /* (model='AMN' refused at construction: member case fam2g_ets_model_amn) */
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
