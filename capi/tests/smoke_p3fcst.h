/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3fcst.h: THE FORECASTERS' SCALAR METHODS FROM PLAIN C (lane P3-M-FCST, 2026-12-06;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 2.2 / 2.3 / 2.6 row M-FCST). Included by capi/tests/capi_smoke.c just before
 * main() (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT, last_error, attr_i64, column_mode and
 * digest_or_refused) and called after column_conformance_case():
 *
 *     #include "smoke_p3fcst.h"     (before int main)
 *     smoke_p3fcst();               (after column_conformance_case(); in main)
 *
 * Every estimator is made BY NAME with a non-default value and fitted on a series this file builds (a forecaster fits
 * y only, series x observations: core/schema/forecast*.json "y:F32[s,o]"). Expectations come from the Python
 * behaviour's source (file:line beside each) or are properties; no number here is invented:
 *
 *   ARIMA      order (1, 0, 0), maxiter=200, two series of 30 (as smoke_fam2g.h):
 *              forecast(steps=3) through mojolearn_member_call_named (query 0 + 1 in flags, no X) equals
 *              predict(start=30, end=33) (bindings/mojolearn/_arima_impl.py:617 "Identical to predict(n_obs,
 *              n_obs + steps)"; exact bits on an identical library, 1e-5 relative on a fast one); predict() with no
 *              keyword is predict(start=0, end=None) (the defaults, _arima_impl.py:576) and is finite for d + s D = 0
 *              (:572 "PREDICTIONS BEFORE d + s * D ARE NaN": none here); the door's refusals in its words
 *              (bindings/tsa_arima_native_door.mojo): forecast() without steps (Python's argument TypeError for
 *              `forecast(self, steps, exog=None)`, _arima_impl.py:615), steps=0 (:432 "steps must be >= 1"),
 *              start == end (:432 "need start < end; end is excluded"), an exog for a fit without regressors (:437),
 *              a dst that is not series x width (the C form's own words); the named views of params_
 *              (bindings/arima_lifecycle_pyapi_door.mojo:142-166 arima_parameter: with an intercept and no exog,
 *              mu_ is column 0, ar_ column 1, sigma2_ the last, ma_ zero-width), k_ 1 (trend None with d + D == 0,
 *              _arima_impl.py:252), fx_ one value per series, beta_ refused in its words (:137), input_copied_
 *              c_pending in the schema's words; trend='n': mu_ refused in its words (:135) BEFORE a fit (the door
 *              reads k_ first); two fits of one series give one digest (identical mode).
 *   AutoTheta  decomposition_type='additive', one series of 24 (as smoke_fam2g.h): model_ / info_ refused before a
 *              predict (the Python class sets them in predict, _x_sequence_theta.py:64-69); predict(h=5) finite, 1 x 5;
 *              model_ is the name of info_ column 4 (bindings/xseq_forecast_native_door.mojo:323
 *              `_theta_model_names`), a TEXT value of one of STM / OTM / DSTM / DOTM; predict() with no keyword is
 *              Python's argument TypeError (AutoTheta.predict(self, h, ...), _x_sequence_theta.py:155); level='x'
 *              (:241 "Theta: prediction intervals (level) are not implemented"); h=-1 (numpy's words for the forecast
 *              array, xseq_forecast_native_door.mojo:292); forecast(y, h=5) through mojolearn_member_fit with
 *              fit_output PREDICT equals fit(y).predict(h=5) (_x_sequence_theta.py:179 "Equivalent to
 *              fit(y).predict(h)"; exact on an identical library); forecast(fitted=True) refused (:805).
 *   Theta      the same series: predict(h=4) finite; predict() without h names AutoTheta (the defining class).
 *   ETS        damped=False: info_ refused before a predict; predict(h=4) finite; seasonal_states_ of a fit that
 *              kept no season (season_length 1) refused as Python never sets it (xseq_forecast_native_door.mojo:616);
 *              level=1 refused (:529).
 *   DampedETS  alpha=0.5: predict(h=2) finite; predict() without h names ETS (the defining class).
 *
 * The forecast(y, h) cases need SHARED NEED 1 of ~/mojolearn-evidence/briefs-20261206/p3-m-fcst-RESULT.md (the fit's
 * keyword view chosen by its fit_output, core/member_host_door.mojo `_fit_steps`).
 *
 * Lane AUDIT-P3-M-FCST added: ARIMA predict() / forecast(3) before a fit in Python's words (the public door's
 * NotFittedError for predict, "call fit() before forecast"); Theta's model_ and predict(h) before a fit and
 * AutoTheta's / ETS's info_ / model_ before a predict in Python's words with the caller's class ("'Theta' object has
 * no attribute 'model_'", "This Theta instance is not fitted yet ..."); AutoTheta.predict(5, X) equal to predict(5)
 * (Python's X is "Unused"); DampedETS.seasonal_states_ refused. The class-named texts need SHARED NEED A of
 * ~/mojolearn-evidence/briefs-20261206/audit-p3-m-fcst-RESULT.md (`{estimator}` filled on the raise edge).
 *
 * One small part, serial by nature (its cases share one library load and one series).
 */
#ifndef MOJOLEARN_SMOKE_P3FCST_H
#define MOJOLEARN_SMOKE_P3FCST_H

enum { P3F_S = 2, P3F_T = 30, P3F_N = 24 };

/* a PREDICT through mojolearn_member_call_named: `query1` the method's query + 1 (0 none), `n` keywords (INT values
 * in `integers` / `numbers`, TEXT values in `texts`), `x` the future regressors (NULL none), dst rows x cols */
static int64_t p3f_call(int64_t family, int64_t state, int64_t query1, int64_t n, const char *const *keys,
                        const int64_t *kinds, const double *numbers, const int64_t *integers, const char *const *texts,
                        const float *x, int64_t x_rows, int64_t x_cols, float *dst, int64_t rows, int64_t cols) {
    void *dsts[1] = {dst};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {rows, cols};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = -1;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, x, x ? x_rows : 0, x ? x_cols : 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, n, keys, kinds,
                                       numbers, integers, texts, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts,
                                       ranks, shapes, dtypes, query1, NULL, &result);
}

static int p3f_finite(const float *v, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* equal bits on an identical library, 1e-5 relative on a fast one (fast promises no identical bits) */
static int p3f_same(const float *a, const float *b, int n) {
    if (column_mode == MOJOLEARN_MODE_IDENTICAL) return memcmp(a, b, (size_t)n * sizeof(float)) == 0;
    for (int i = 0; i < n; i++)
        if (fabs((double)a[i] - b[i]) > 1e-5 * (1.0 + fabs((double)a[i]))) return 0;
    return 1;
}

/* the two series of smoke_fam2g.h's ARIMA case (series-major: S x T) */
static void p3f_series(float *y) {
    for (int s = 0; s < P3F_S; s++) {
        float prev = 0.0f;
        for (int t = 0; t < P3F_T; t++) {
            prev = 0.5f * prev + (float)sin(0.7 * t + s);
            y[s * P3F_T + t] = prev;
        }
    }
}

/* ARIMA(maxiter=200) fitted on the two series */
static int64_t p3f_arima(int64_t *family, const float *y) {
    const char *k[1] = {"maxiter"};
    int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double nn[1] = {200};
    int64_t ii[1] = {200};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named("ARIMA", 1, k, kk, nn, ii, NULL, NULL, family, &state));
    OK(mojolearn_member_fit(*family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, P3F_S, P3F_T, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    return state;
}

static void p3f_arima_case(void) {
    float y[P3F_S * P3F_T];
    p3f_series(y);
    int64_t family = -1;
    int64_t state = p3f_arima(&family, y);
    CHECK(family == MOJOLEARN_FAMILY_FORECAST, "ARIMA family %lld", (long long)family);
    const int64_t ints[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    /* forecast(steps=3): the query 0 (core/schema/forecast.json "query": 0), flags query + 1 */
    const char *sk[1] = {"steps"};
    double sn[1] = {3};
    int64_t si[1] = {3};
    float fc[P3F_S * 3], span[P3F_S * 3];
    for (int i = 0; i < P3F_S * 3; i++) fc[i] = span[i] = NAN;
    OK(p3f_call(family, state, 1, 1, sk, ints, sn, si, NULL, NULL, 0, 0, fc, P3F_S, 3));
    CHECK(p3f_finite(fc, P3F_S * 3), "ARIMA.forecast(3) is not finite");
    /* predict(start=30, end=33): the same values (_arima_impl.py:617) */
    const char *pk[2] = {"start", "end"};
    double pn[2] = {P3F_T, P3F_T + 3};
    int64_t pi[2] = {P3F_T, P3F_T + 3};
    OK(p3f_call(family, state, 0, 2, pk, ints, pn, pi, NULL, NULL, 0, 0, span, P3F_S, 3));
    CHECK(p3f_same(fc, span, P3F_S * 3), "ARIMA.forecast(3) differs from predict(30, 33)");
    /* predict() (no keyword) is predict(start=0, end=None): series x n_obs, finite for d + s D = 0 */
    static float plain[P3F_S * P3F_T], given[P3F_S * P3F_T];
    OK(p3f_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, plain, P3F_S, P3F_T));
    CHECK(p3f_finite(plain, P3F_S * P3F_T), "ARIMA.predict() is not finite");
    double zn[1] = {0};
    int64_t zi[1] = {0};
    OK(p3f_call(family, state, 0, 1, pk, ints, zn, zi, NULL, NULL, 0, 0, given, P3F_S, P3F_T));
    CHECK(memcmp(plain, given, sizeof plain) == 0, "ARIMA.predict() differs from predict(start=0)");
    /* the plain ABI 8 call is the same predict() (no keyword: the defaults) */
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0,
                             0, given, P3F_S, P3F_T, MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(memcmp(plain, given, sizeof plain) == 0, "ARIMA predict through mojolearn_member_call differs");
    /* the door's refusals, in its words */
    REFUSED(p3f_call(family, state, 1, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, fc, P3F_S, 3), "ARIMA.forecast()");
    EXPECT_TEXT("TypeError: ARIMA.forecast() missing 1 required positional argument: 'steps'");
    double zero[1] = {0};
    int64_t izero[1] = {0};
    REFUSED(p3f_call(family, state, 1, 1, sk, ints, zero, izero, NULL, NULL, 0, 0, fc, P3F_S, 0), "ARIMA.forecast(0)");
    EXPECT_TEXT("ValueError: mojolearn ARIMA: steps must be >= 1");
    double en[2] = {5, 5};
    int64_t ei[2] = {5, 5};
    REFUSED(p3f_call(family, state, 0, 2, pk, ints, en, ei, NULL, NULL, 0, 0, fc, P3F_S, 0), "ARIMA.predict(5, 5)");
    EXPECT_TEXT("ValueError: mojolearn ARIMA: need start < end; end is excluded");
    float exog[P3F_S * 3];
    for (int i = 0; i < P3F_S * 3; i++) exog[i] = 1.0f;
    REFUSED(p3f_call(family, state, 1, 1, sk, ints, sn, si, NULL, exog, P3F_S * 3, 1, fc, P3F_S, 3),
            "ARIMA.forecast(3, exog) without regressors");
    EXPECT_TEXT("ValueError: mojolearn ARIMA: a value was given for `exog` but the model was fit without any regression "
                "component");
    REFUSED(p3f_call(family, state, 1, 1, sk, ints, sn, si, NULL, NULL, 0, 0, fc, P3F_S, 2), "ARIMA.forecast(3) into S x 2");
    EXPECT_TEXT("ValueError: ARIMA.forecast writes series x steps = 2 x 3 values; the output buffer is 2 x 2");
    /* the named views of params_ (arima_parameter: intercept 1, no exog, p 1, q 0) */
    float params[P3F_S * 3], view[P3F_S];
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("ARIMA", state, "params_", params, (int64_t)sizeof params, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    CHECK(r == P3F_S && c == 3, "ARIMA params_ %lld x %lld", (long long)r, (long long)c);
    const char *named[3] = {"mu_", "ar_", "sigma2_"};
    for (int a = 0; a < 3; a++) {
        OK(mojolearn_estimator_attribute("ARIMA", state, named[a], view, (int64_t)sizeof view, MOJOLEARN_DTYPE_F32, &r, &c,
                                         &t));
        CHECK(r * c == P3F_S, "ARIMA.%s holds %lld values (expected %d)", named[a], (long long)(r * c), P3F_S);
        for (int s = 0; s < P3F_S; s++)
            CHECK(view[s] == params[s * 3 + a], "ARIMA.%s[%d] %g, params_[%d][%d] %g", named[a], s, view[s], s, a,
                  params[s * 3 + a]);
    }
    OK(mojolearn_estimator_attribute("ARIMA", state, "ma_", NULL, 0, -1, &r, &c, &t));
    CHECK(r * c == 0, "ARIMA.ma_ of q 0 holds %lld values (zero-width)", (long long)(r * c));
    OK(mojolearn_estimator_attribute("ARIMA", state, "fx_", view, (int64_t)sizeof view, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r * c == P3F_S, "ARIMA.fx_ holds %lld values", (long long)(r * c));
    CHECK(attr_i64("ARIMA", state, "k_") == 1, "ARIMA.k_ (trend None, d + D == 0: an intercept)");
    REFUSED(mojolearn_estimator_attribute("ARIMA", state, "beta_", NULL, 0, -1, &r, &c, &t), "ARIMA.beta_ without exog");
    EXPECT_TEXT("AttributeError: mojolearn ARIMA: there is no beta_ because this model was fit without exogenous "
                "regressors; pass exog to fit");
    /* input_copied_ is served since lane lack-a (SCHEMA_ATTR_FIT_COPIED: whether the core's cast copied the series), one
       byte read as stored (rt-classical: this asserted the stale "not served yet" refusal) */
    {
        uint8_t copied = 2;
        OK(mojolearn_estimator_attribute("ARIMA", state, "input_copied_", &copied, (int64_t)sizeof copied, -1, &r, &c,
                                         &t));
        CHECK(r * c == 1 && t == MOJOLEARN_DTYPE_U8 && (copied == 0 || copied == 1),
              "ARIMA.input_copied_ %lld x %lld dtype %lld = %d, want one byte 0 / 1", (long long)r, (long long)c,
              (long long)t, (int)copied);
    }
    if (column_mode == MOJOLEARN_MODE_IDENTICAL) {
        int64_t family2 = -1;
        int64_t again = p3f_arima(&family2, y);
        char a[65], b[65];
        (void)digest_or_refused("ARIMA", family, state, a);
        (void)digest_or_refused("ARIMA", family2, again, b);
        CHECK(strcmp(a, b) == 0, "ARIMA: two fits of one series gave digests %s and %s", a, b);
        OK(mojolearn_member_free(family2, again));
    }
    OK(mojolearn_member_free(family, state));
    /* trend='n': no intercept, so mu_ is refused before any fit (the door reads k_ first) */
    const char *nk[1] = {"trend"};
    int64_t nkk[1] = {MOJOLEARN_VALUE_TEXT};
    double nnn[1] = {0};
    const char *nt[1] = {"n"};
    OK(mojolearn_estimator_new_named("ARIMA", 1, nk, nkk, nnn, NULL, nt, NULL, &family, &state));
    CHECK(attr_i64("ARIMA", state, "k_") == 0, "ARIMA(trend='n').k_");
    REFUSED(mojolearn_estimator_attribute("ARIMA", state, "mu_", NULL, 0, -1, &r, &c, &t), "ARIMA(trend='n').mu_");
    EXPECT_TEXT("AttributeError: mojolearn ARIMA: there is no mu_ because this model has no intercept; construct with "
                "trend='c'");
    /* predict / forecast before a fit (lane AUDIT-P3-M-FCST): predict() is the public door's NotFittedError
     * (bindings/tsa_public_native_door.mojo TSA_OPN_ARIMA_PREDICT classical_require_fitted, classical_exceptions_door
     * .mojo:82), forecast(3) the door's own (tsa_arima_native_door.mojo:399) */
    REFUSED(p3f_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, plain, P3F_S, P3F_T),
            "ARIMA.predict() before fit");
    EXPECT_TEXT("NotFittedError: This ARIMA instance is not fitted yet. Call 'fit' with appropriate arguments before "
                "using predict.");
    REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                                  NULL, 0, 0, plain, P3F_S, P3F_T, MOJOLEARN_DTYPE_F32, 0, NULL),
            "ARIMA predict through mojolearn_member_call before fit");
    EXPECT_TEXT("NotFittedError: This ARIMA instance is not fitted yet. Call 'fit' with appropriate arguments before "
                "using predict.");
    REFUSED(p3f_call(family, state, 1, 1, sk, ints, sn, si, NULL, NULL, 0, 0, fc, P3F_S, 3), "ARIMA.forecast(3) before fit");
    EXPECT_TEXT("ValueError: mojolearn ARIMA: call fit() before forecast");
    OK(mojolearn_member_free(family, state));
}

/* the one series of smoke_fam2g.h's theta case */
static void p3f_theta_series(float *y) {
    for (int t = 0; t < P3F_N; t++) y[t] = 10.0f + (float)sin(0.5 * t) + 0.1f * (float)t;
}

static void p3f_theta_case(void) {
    float y[P3F_N];
    p3f_theta_series(y);
    const char *dk[1] = {"decomposition_type"};
    int64_t dkk[1] = {MOJOLEARN_VALUE_TEXT};
    double dnn[1] = {0};
    const char *dt[1] = {"additive"};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("AutoTheta", 1, dk, dkk, dnn, NULL, dt, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_SEQ, "AutoTheta family %lld", (long long)family);
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, P3F_N, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t r = 0, c = 0, t = -1;
    /* set by predict in the Python class: refused before one */
    /* Python's words: a plain instance attribute not set yet (lane AUDIT-P3-M-FCST; needs SHARED NEED A) */
    REFUSED(mojolearn_estimator_attribute("AutoTheta", state, "model_", NULL, 0, -1, &r, &c, &t), "AutoTheta.model_");
    EXPECT_TEXT("AttributeError: 'AutoTheta' object has no attribute 'model_'");
    REFUSED(mojolearn_estimator_attribute("AutoTheta", state, "info_", NULL, 0, -1, &r, &c, &t), "AutoTheta.info_");
    EXPECT_TEXT("AttributeError: 'AutoTheta' object has no attribute 'info_'");
    const int64_t ints[1] = {MOJOLEARN_VALUE_INT};
    const char *hk[1] = {"h"};
    double hn[1] = {5};
    int64_t hi[1] = {5};
    float fc[5], again[5];
    for (int i = 0; i < 5; i++) fc[i] = again[i] = NAN;
    OK(p3f_call(family, state, 0, 1, hk, ints, hn, hi, NULL, NULL, 0, 0, fc, 1, 5));
    CHECK(p3f_finite(fc, 5), "AutoTheta.predict(5) is not finite");
    /* predict(5, X): Python's X is "Unused" (_x_sequence_theta.py:162): ignored, the same forecast (lane
     * AUDIT-P3-M-FCST: the member refused it as exogenous regressors) */
    float unused[P3F_N];
    for (int i = 0; i < P3F_N; i++) unused[i] = 1.0f;
    OK(p3f_call(family, state, 0, 1, hk, ints, hn, hi, NULL, unused, P3F_N, 1, again, 1, 5));
    CHECK(p3f_same(fc, again, 5), "AutoTheta.predict(5, X) differs from predict(5)");
    for (int i = 0; i < 5; i++) again[i] = NAN;
    /* model_: the name of info_ column 4 (_theta_model_names), one TEXT value */
    float info[8];
    OK(mojolearn_estimator_attribute("AutoTheta", state, "info_", info, (int64_t)sizeof info, MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    CHECK(r == 1 && c == 8, "AutoTheta.info_ %lld x %lld", (long long)r, (long long)c);
    char text[32];
    memset(text, 0, sizeof text);
    OK(mojolearn_estimator_attribute("AutoTheta", state, "model_", text, (int64_t)sizeof text, -1, &r, &c, &t));
    CHECK(t == MOJOLEARN_DTYPE_TEXT, "AutoTheta.model_ dtype %lld (expected TEXT)", (long long)t);
    const char *names[4] = {"STM", "OTM", "DSTM", "DOTM"};
    int code = (int)info[4];
    CHECK(code >= 0 && code < 4 && strcmp(text, names[code < 0 || code > 3 ? 0 : code]) == 0 &&
              c == (int64_t)strlen(text) + 1,
          "AutoTheta.model_ '%s' (%lld bytes), info_[4] %g", text, (long long)c, info[4]);
    /* Python's argument TypeError (AutoTheta.predict(self, h, ...)) and its refusals */
    REFUSED(p3f_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, fc, 1, 5), "AutoTheta.predict()");
    EXPECT_TEXT("TypeError: AutoTheta.predict() missing 1 required positional argument: 'h'");
    const char *lk[2] = {"h", "level"};
    const int64_t lkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double ln[2] = {5, 0};
    int64_t li[2] = {5, 0};
    const char *lt[2] = {NULL, "x"};
    REFUSED(p3f_call(family, state, 0, 2, lk, lkk, ln, li, lt, NULL, 0, 0, fc, 1, 5), "AutoTheta.predict(5, level='x')");
    EXPECT_TEXT("NotImplementedError: Theta: prediction intervals (level) are not implemented");
    double mn[1] = {-1};
    int64_t mi[1] = {-1};
    REFUSED(p3f_call(family, state, 0, 1, hk, ints, mn, mi, NULL, NULL, 0, 0, fc, 1, 0), "AutoTheta.predict(-1)");
    EXPECT_TEXT("ValueError: negative dimensions are not allowed");
    OK(mojolearn_member_free(family, state));
    /* forecast(y, h=5): one FIT with fit_output PREDICT, equal to fit(y).predict(h=5) above */
    OK(mojolearn_estimator_new_named("AutoTheta", 1, dk, dkk, dnn, NULL, dt, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, P3F_N, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, again, 1, 5, MOJOLEARN_DTYPE_F32, 1, hk, ints,
                            hn, hi, NULL, NULL));
    CHECK(p3f_same(fc, again, 5), "AutoTheta.forecast(y, 5) differs from fit(y).predict(5)");
    const char *fk[2] = {"h", "fitted"};
    const int64_t fkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double fn[2] = {5, 1};
    int64_t fi[2] = {5, 1};
    REFUSED(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, P3F_N, MOJOLEARN_DTYPE_F32, NULL,
                                 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, again, 1, 5, MOJOLEARN_DTYPE_F32, 2,
                                 fk, fkk, fn, fi, NULL, NULL), "AutoTheta.forecast(y, 5, fitted=True)");
    EXPECT_TEXT("NotImplementedError: Theta: fitted values are not implemented");
    OK(mojolearn_member_free(family, state));
    /* Theta: predict(h=4); its predict() names the defining class, AutoTheta */
    OK(mojolearn_estimator_new_named("Theta", 1, dk, dkk, dnn, NULL, dt, NULL, &family, &state));
    /* before a fit: model_ is no attribute, predict(h=5) is Python's NotFittedError naming the caller's class
     * (bindings/xseq_forecast_native_door.mojo xseq_forecast step 3, classical_exceptions_door.mojo:82; lane
     * AUDIT-P3-M-FCST, needs SHARED NEED A) */
    REFUSED(mojolearn_estimator_attribute("Theta", state, "model_", NULL, 0, -1, &r, &c, &t), "Theta.model_ before fit");
    EXPECT_TEXT("AttributeError: 'Theta' object has no attribute 'model_'");
    REFUSED(p3f_call(family, state, 0, 1, hk, ints, hn, hi, NULL, NULL, 0, 0, fc, 1, 5), "Theta.predict(5) before fit");
    EXPECT_TEXT("NotFittedError: This Theta instance is not fitted yet. Call 'fit' with appropriate arguments before "
                "using predict.");
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, P3F_N, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    double fourn[1] = {4};
    int64_t fouri[1] = {4};
    OK(p3f_call(family, state, 0, 1, hk, ints, fourn, fouri, NULL, NULL, 0, 0, fc, 1, 4));
    CHECK(p3f_finite(fc, 4), "Theta.predict(4) is not finite");
    REFUSED(p3f_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, fc, 1, 4), "Theta.predict()");
    EXPECT_TEXT("TypeError: AutoTheta.predict() missing 1 required positional argument: 'h'");
    OK(mojolearn_member_free(family, state));
}

static void p3f_ets_case(void) {
    float y[P3F_N];
    p3f_theta_series(y);
    const char *ek[1] = {"damped"};
    int64_t ekk[1] = {MOJOLEARN_VALUE_BOOL};
    double enn[1] = {0};
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_new_named("ETS", 1, ek, ekk, enn, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, P3F_N, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    REFUSED(mojolearn_estimator_attribute("ETS", state, "info_", NULL, 0, -1, &r, &c, &t), "ETS.info_ before predict");
    EXPECT_TEXT("AttributeError: 'ETS' object has no attribute 'info_'");
    const int64_t ints[1] = {MOJOLEARN_VALUE_INT};
    const char *hk[1] = {"h"};
    double hn[1] = {4};
    int64_t hi[1] = {4};
    float fc[4];
    for (int i = 0; i < 4; i++) fc[i] = NAN;
    OK(p3f_call(family, state, 0, 1, hk, ints, hn, hi, NULL, NULL, 0, 0, fc, 1, 4));
    CHECK(p3f_finite(fc, 4), "ETS.predict(4) is not finite");
    float info[10];
    OK(mojolearn_estimator_attribute("ETS", state, "info_", info, (int64_t)sizeof info, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r == 1 && c == 10, "ETS.info_ %lld x %lld", (long long)r, (long long)c);
    REFUSED(mojolearn_estimator_attribute("ETS", state, "seasonal_states_", NULL, 0, -1, &r, &c, &t),
            "ETS.seasonal_states_ of a fit with no season");
    EXPECT_TEXT("AttributeError: 'ETS' object has no attribute 'seasonal_states_'");
    const char *lk[2] = {"h", "level"};
    const int64_t lkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double ln[2] = {4, 1};
    int64_t li[2] = {4, 1};
    REFUSED(p3f_call(family, state, 0, 2, lk, lkk, ln, li, NULL, NULL, 0, 0, fc, 1, 4), "ETS.predict(4, level=1)");
    EXPECT_TEXT("NotImplementedError: ETS: prediction intervals are not implemented");
    OK(mojolearn_member_free(family, state));
    /* DampedETS(alpha=0.5): predict(h=2); its predict() names the defining class, ETS */
    const char *ak[1] = {"alpha"};
    int64_t akk[1] = {MOJOLEARN_VALUE_FLOAT};
    double ann[1] = {0.5};
    OK(mojolearn_estimator_new_named("DampedETS", 1, ak, akk, ann, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, 1, P3F_N, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    double twon[1] = {2};
    int64_t twoi[1] = {2};
    OK(p3f_call(family, state, 0, 1, hk, ints, twon, twoi, NULL, NULL, 0, 0, fc, 1, 2));
    CHECK(p3f_finite(fc, 2), "DampedETS.predict(2) is not finite");
    REFUSED(p3f_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, fc, 1, 2), "DampedETS.predict()");
    EXPECT_TEXT("TypeError: ETS.predict() missing 1 required positional argument: 'h'");
    /* DampedETS keeps no season, so Python never sets seasonal_states_ (its schema lists none: the C library's
     * attribute lookup refuses it in Python's words, with the caller's class) */
    REFUSED(mojolearn_estimator_attribute("DampedETS", state, "seasonal_states_", NULL, 0, -1, &r, &c, &t),
            "DampedETS.seasonal_states_");
    EXPECT_TEXT("AttributeError: 'DampedETS' object has no attribute 'seasonal_states_'");
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3fcst(void) {
    p3f_arima_case();
    p3f_theta_case();
    p3f_ets_case();
}

#endif /* MOJOLEARN_SMOKE_P3FCST_H */
