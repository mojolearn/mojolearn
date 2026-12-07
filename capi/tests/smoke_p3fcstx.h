/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3fcstx.h: THE FORECAST_X FAMILY (58) FROM PLAIN C (lane P3-N-FCST, 2026-12-06; docs/plans/
 * C_LIBRARY_PASS3_SPEC.md 5.1 and row N-FCST of 7.1; core/schema/forecast_x.json; sequence/forecast_x_member.mojo).
 * Included by capi/tests/capi_smoke.c just before main() (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT,
 * last_error, attr_i64, column_mode and digest_or_refused) and called after column_conformance_case():
 *
 *     #include "smoke_p3fcstx.h"    (before int main)
 *     smoke_p3fcstx();              (after column_conformance_case(); in main)
 *
 * Every estimator is made BY NAME with a non-default value and fitted on a series this file builds. Expectations come
 * from the Python behaviour's source (file:line beside each) or are properties of the method; no number is invented:
 *
 *   Croston*   (_x_sequence_croston.py) predict(h) is flat: every row its series' mean_ (:88-90 "each series'
 *              fitted demand rate, repeated h times"); forecast(y, h) equals fit(y).predict(h) (:112); CrostonSBA is
 *              the classic forecast times 0.95 (:204, float32 tolerance); the door's refusals (bindings/
 *              xseq_forecast_native_door.mojo): predict() without h (Python's argument TypeError naming _Croston),
 *              h=-1 (sequence/xseq_forecast_run.mojo:98-100), level (:391-392), fit with X (:360), forecast
 *              fitted=True (:804-805), predict and mean_ before a fit (classical_require_fitted; a plain attribute).
 *   GARCH      (_x_sequence_garch.py) forecast(2) is the first 2 columns of a fit at horizon 3 (the door's slice
 *              [:, :h], xseq_forecast_native_door.mojo:796); forecast(5) refits the stored series (:786-791) and is
 *              finite; params_ is series x (2 + p + o + q) (:60); the construction rules
 *              (bindings/forecast_initialize_pyapi_pack.mojo:72-84) and the fit's (xseq_forecast_run.mojo:222-229).
 *   VAR        (_x_sequence_var.py) VARResults' attributes: params (k_trend + neqs * k_ar) x neqs (:21), intercept the
 *              params' first row and coefs[i][a][c] = params[1 + i * neqs + c][a] (core/xseq_marshal.mojo
 *              xseq_var_blocks, the door's _var_publish), fittedvalues + resid = endog[k_ar:] (the same body), nobs
 *              n_obs - k_ar (:40), df_resid nobs - (1 + neqs * k_ar) (forecast_matrix_pyapi_door.mojo:130);
 *              forecast(y, 3) finite steps x neqs; the door's refusals (forecast_matrix_pyapi_door.mojo:84-191).
 *   STL        (_x_sequence_stl.py) observed is the input; seasonal + trend + resid = observed (statsmodels' STL
 *              definition, float32 tolerance); weights are 1 for a non-robust fit (statsmodels' `_stl.pyx` keeps
 *              rw = 1 without robustness); the door's construction refusals (forecast_matrix_pyapi_door.mojo:239-263).
 *   ExponentialSmoothing (_tsa_impl.py) predict(n, n + h) equals forecast(h) "byte for byte" (:639-640, :653);
 *              predict(..., index=1) is column 1; score() is sse_ and score(index=1) sse_[1] (bindings/
 *              tsa_hw_native_door.mojo:483-495); get_level() is level_ transposed (hw_component: the same words);
 *              in-sample times from 2 * seasonal_periods on are finite (:636-638); the door's refusals in its words.
 *   AutoARIMA, ProphetForecaster: refused by name in the schema's words (the owed work, RESULT of lane P3-N-FCST).
 *
 *   GARCH dist='t', simulate and forecast(method='simulation') (audit-p3-n-fcst over lane audit-new-finance):
 *              expectations derived from the mathematics beside each case (fx_garch_t_case, fx_garch_sim_case).
 *
 * VAR.neqs before a fit, STL's empty-endog refusal at construction and VAR's vector-endog refusal need SHARED NEED C
 * of ~/mojolearn-evidence/briefs-20261206/audit-p3-n-fcst-RESULT.md and SHARED NEED 2 of audit-p3-m-xnb-RESULT.md
 * (`ndim_text`). The forecast(y, h) case of Croston needs SHARED NEED 1 of ~/mojolearn-evidence/briefs-20261206/p3-m-fcst-RESULT.md
 * (the fit's keyword view by its fit_output); the class-named texts need SHARED NEED A of
 * ~/mojolearn-evidence/briefs-20261206/audit-p3-m-fcst-RESULT.md (`{estimator}` filled on the raise edge).
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3FCSTX_H
#define MOJOLEARN_SMOKE_P3FCSTX_H

enum { FX_S = 2, FX_T = 24, FX_G = 60, FX_V = 40, FX_P = 48 };
#define FX_PI 3.14159265358979323846

/* a PREDICT through mojolearn_member_call_named: `query1` the method's query + 1 (0 none), `n` keywords, `x` the
 * call's X (NULL none), dst rows x cols */
static int64_t fx_call(int64_t family, int64_t state, int64_t query1, int64_t n, const char *const *keys,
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

/* one INT keyword */
static int64_t fx_int1(int64_t family, int64_t state, int64_t query1, const char *key, int64_t value, float *dst,
                       int64_t rows, int64_t cols) {
    const char *k[1] = {key};
    const int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double n[1] = {(double)value};
    int64_t i[1] = {value};
    return fx_call(family, state, query1, 1, k, kk, n, i, NULL, NULL, 0, 0, dst, rows, cols);
}

/* a fit of y only (series x observations), or of nothing (an aux_lent estimator: endog is the constructor's) */
static int64_t fx_fit(int64_t family, int64_t state, const float *y, int64_t rows, int64_t cols, int64_t n,
                      const char *const *keys, const int64_t *kinds, const double *numbers, const int64_t *integers,
                      const char *const *texts) {
    return mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, y ? rows : 0, y ? cols : 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, n, keys,
                                kinds, numbers, integers, texts, NULL);
}

/* a construction by name with one ARRAY `endog` (rows x cols doubles; cols 0: a vector) and up to 3 more values */
static int64_t fx_new_endog(const char *est, const double *endog, int64_t rows, int64_t cols, int64_t n,
                            const char *const *keys, const int64_t *kinds, const double *numbers,
                            const int64_t *integers, const char *const *texts, int64_t *family, int64_t *state) {
    const char *k[4] = {"endog", NULL, NULL, NULL};
    int64_t kk[4] = {MOJOLEARN_VALUE_ARRAY, 0, 0, 0};
    double nn[4] = {(double)cols, 0, 0, 0};
    int64_t ii[4] = {rows * (cols > 0 ? cols : 1), 0, 0, 0};
    const char *tt[4] = {NULL, NULL, NULL, NULL};
    const double *uu[4] = {endog, NULL, NULL, NULL};
    for (int64_t j = 0; j < n && j < 3; j++) {
        k[j + 1] = keys[j];
        kk[j + 1] = kinds[j];
        nn[j + 1] = numbers ? numbers[j] : 0.0;
        ii[j + 1] = integers ? integers[j] : 0;
        tt[j + 1] = texts ? texts[j] : NULL;
    }
    return mojolearn_estimator_new_named(est, 1 + (n < 3 ? n : 3), k, kk, nn, ii, tt, uu, family, state);
}

static int fx_finite(const float *v, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static int fx_close(double a, double b, double tol) { return fabs(a - b) <= tol * (1.0 + fabs(a)); }

static void fx_expect_prefix(const char *prefix) {
    CHECK(strncmp(last_error(), prefix, strlen(prefix)) == 0, "refusal text\n  got:  %s\n  want: %s...", last_error(),
          prefix);
}

/* ------------------------------------------------------------------ Croston */

static void fx_croston_series(float *y) {
    for (int s = 0; s < FX_S; s++)
        for (int t = 0; t < FX_T; t++) y[s * FX_T + t] = (t % 3 == s) ? (float)(1 + (t + s) % 5) : 0.0f;
}

static void fx_croston_case(void) {
    float y[FX_S * FX_T];
    fx_croston_series(y);
    const char *ak[1] = {"alias"};
    int64_t akk[1] = {MOJOLEARN_VALUE_TEXT};
    double ann[1] = {0};
    const char *at[1] = {"demand"};
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_new_named("CrostonClassic", 1, ak, akk, ann, NULL, at, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_X, "CrostonClassic family %lld", (long long)family);
    float fc[FX_S * 4];
    /* before a fit: Python's NotFittedError (xseq_forecast_native_door.mojo:873) and the plain attribute */
    REFUSED(fx_int1(family, state, 0, "h", 4, fc, FX_S, 4), "CrostonClassic.predict(4) before fit");
    EXPECT_TEXT("NotFittedError: This CrostonClassic instance is not fitted yet. Call 'fit' with appropriate arguments "
                "before using predict.");
    REFUSED(mojolearn_estimator_attribute("CrostonClassic", state, "mean_", NULL, 0, -1, &r, &c, &t),
            "CrostonClassic.mean_ before fit");
    EXPECT_TEXT("AttributeError: 'CrostonClassic' object has no attribute 'mean_'");
    OK(fx_fit(family, state, y, FX_S, FX_T, 0, NULL, NULL, NULL, NULL, NULL));
    float mean[FX_S];
    OK(mojolearn_estimator_attribute("CrostonClassic", state, "mean_", mean, (int64_t)sizeof mean, MOJOLEARN_DTYPE_F32,
                                     &r, &c, &t));
    CHECK(r * c == FX_S && fx_finite(mean, FX_S), "CrostonClassic.mean_ %lld x %lld", (long long)r, (long long)c);
    OK(fx_int1(family, state, 0, "h", 4, fc, FX_S, 4));
    for (int s = 0; s < FX_S; s++)
        for (int j = 0; j < 4; j++)
            CHECK(fc[s * 4 + j] == mean[s], "CrostonClassic.predict(4)[%d][%d] %g, mean_[%d] %g", s, j, fc[s * 4 + j], s,
                  mean[s]);
    /* refusals in the door's words */
    REFUSED(fx_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, fc, FX_S, 4),
            "CrostonClassic.predict()");
    EXPECT_TEXT("TypeError: _Croston.predict() missing 1 required positional argument: 'h'");
    REFUSED(fx_int1(family, state, 0, "h", -1, fc, FX_S, 0), "CrostonClassic.predict(-1)");
    EXPECT_TEXT("Croston: h must be >= 0");
    const char *lk[2] = {"h", "level"};
    const int64_t lkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double ln[2] = {4, 90};
    int64_t li[2] = {4, 90};
    REFUSED(fx_call(family, state, 0, 2, lk, lkk, ln, li, NULL, NULL, 0, 0, fc, FX_S, 4), "CrostonClassic level=90");
    EXPECT_TEXT("NotImplementedError: Croston: prediction intervals are not implemented");
    float x[FX_T];
    for (int i = 0; i < FX_T; i++) x[i] = 1.0f;
    REFUSED(mojolearn_member_fit(family, state, x, FX_T, 1, MOJOLEARN_DTYPE_F32, y, FX_S, FX_T, MOJOLEARN_DTYPE_F32, NULL,
                                 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "CrostonClassic.fit(y, X)");
    EXPECT_TEXT("NotImplementedError: Croston: exogenous regressors are not supported (nor in the reference)");
    OK(mojolearn_member_free(family, state));
    /* forecast(y, h=4): one FIT with fit_output PREDICT, equal to fit(y).predict(4) */
    OK(mojolearn_estimator_new_named("CrostonClassic", 1, ak, akk, ann, NULL, at, NULL, &family, &state));
    const char *hk[1] = {"h"};
    const int64_t ints[1] = {MOJOLEARN_VALUE_INT};
    double hn[1] = {4};
    int64_t hi[1] = {4};
    float again[FX_S * 4];
    OK(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, FX_S, FX_T, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, again, FX_S, 4, MOJOLEARN_DTYPE_F32, 1, hk,
                            ints, hn, hi, NULL, NULL));
    CHECK(memcmp(fc, again, sizeof fc) == 0, "CrostonClassic.forecast(y, 4) differs from fit(y).predict(4)");
    /* forecast(2 y, h=-1) is refused by its predict and keeps the previous fit: the door stages the fit and commits
     * it only after the predict returned (xseq_forecast_native_door.mojo:767-820, `forecast_commit` at :820) */
    {
        float y2[FX_S * FX_T];
        for (int i = 0; i < FX_S * FX_T; i++) y2[i] = 2.0f * y[i];
        double mn[1] = {-1};
        int64_t mi[1] = {-1};
        float none[1];
        REFUSED(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y2, FX_S, FX_T, MOJOLEARN_DTYPE_F32,
                                     NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, none, FX_S, 0,
                                     MOJOLEARN_DTYPE_F32, 1, hk, ints, mn, mi, NULL, NULL),
                "CrostonClassic.forecast(2 y, -1)");
        EXPECT_TEXT("Croston: h must be >= 0");
        float kept[FX_S * 4];
        OK(fx_int1(family, state, 0, "h", 4, kept, FX_S, 4));
        CHECK(memcmp(kept, again, sizeof kept) == 0, "CrostonClassic: a refused forecast(2 y, -1) replaced the fit");
    }
    const char *fk[2] = {"h", "fitted"};
    const int64_t fkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double fn[2] = {4, 1};
    int64_t fi[2] = {4, 1};
    REFUSED(mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, FX_S, FX_T, MOJOLEARN_DTYPE_F32, NULL,
                                 0, MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_PREDICT, again, FX_S, 4, MOJOLEARN_DTYPE_F32,
                                 2, fk, fkk, fn, fi, NULL, NULL), "CrostonClassic.forecast(y, 4, fitted=True)");
    EXPECT_TEXT("NotImplementedError: croston: fitted values are not implemented");
    OK(mojolearn_member_free(family, state));
    /* CrostonSBA: the classic forecast times 0.95 (_x_sequence_croston.py:204); CrostonOptimized: finite and flat */
    OK(mojolearn_estimator_new_named("CrostonSBA", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(fx_fit(family, state, y, FX_S, FX_T, 0, NULL, NULL, NULL, NULL, NULL));
    OK(fx_int1(family, state, 0, "h", 4, again, FX_S, 4));
    for (int i = 0; i < FX_S * 4; i++)
        CHECK(fx_close(0.95 * fc[i], again[i], 1e-6), "CrostonSBA %g, 0.95 x classic %g", again[i], 0.95 * fc[i]);
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_estimator_new_named("CrostonOptimized", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(fx_fit(family, state, y, FX_S, FX_T, 0, NULL, NULL, NULL, NULL, NULL));
    OK(fx_int1(family, state, 0, "h", 4, again, FX_S, 4));
    CHECK(fx_finite(again, FX_S * 4) && again[0] == again[3] && again[4] == again[7], "CrostonOptimized is not flat");
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ GARCH */

static void fx_garch_series(float *y) {
    for (int s = 0; s < FX_S; s++)
        for (int t = 0; t < FX_G; t++)
            y[s * FX_G + t] = (float)(sin(1.3 * t + s) * (1.0 + 0.5 * sin(0.1 * t)) + 0.2 * cos(2.9 * t));
}

static void fx_garch_case(void) {
    float y[FX_S * FX_G];
    fx_garch_series(y);
    const char *mk[1] = {"mean"};
    int64_t mkk[1] = {MOJOLEARN_VALUE_TEXT};
    double mnn[1] = {0};
    const char *mt[1] = {"Zero"};
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_new_named("GARCH", 1, mk, mkk, mnn, NULL, mt, NULL, &family, &state));
    float fc[FX_S * 5];
    REFUSED(fx_int1(family, state, 0, "horizon", 1, fc, FX_S, 1), "GARCH.forecast(1) before fit");
    EXPECT_TEXT("AttributeError: GARCH: call fit() before forecast()");
    const char *hk[1] = {"horizon"};
    const int64_t ints[1] = {MOJOLEARN_VALUE_INT};
    double hn[1] = {3};
    int64_t hi[1] = {3};
    OK(fx_fit(family, state, y, FX_S, FX_G, 1, hk, ints, hn, hi, NULL));
    float three[FX_S * 3], two[FX_S * 2];
    OK(fx_int1(family, state, 0, "horizon", 3, three, FX_S, 3));
    OK(fx_int1(family, state, 0, "horizon", 2, two, FX_S, 2));
    for (int s = 0; s < FX_S; s++)
        for (int j = 0; j < 2; j++)
            CHECK(two[s * 2 + j] == three[s * 3 + j], "GARCH.forecast(2) is not the first columns of forecast(3)");
    CHECK(fx_finite(three, FX_S * 3), "GARCH.forecast(3) is not finite");
    OK(fx_int1(family, state, 0, "horizon", 0, fc, FX_S, 0)); /* the slice [:, :0]: no column */
    OK(fx_int1(family, state, 0, "horizon", 5, fc, FX_S, 5)); /* longer than the fit's: a refit */
    CHECK(fx_finite(fc, FX_S * 5), "GARCH.forecast(5) after the refit is not finite");
    float params[FX_S * 4];
    OK(mojolearn_estimator_attribute("GARCH", state, "params_", params, (int64_t)sizeof params, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    CHECK(r == FX_S && c == 4, "GARCH.params_ %lld x %lld (p 1, o 0, q 1: 2 + p + o + q)", (long long)r, (long long)c);
    static float vol[FX_S * FX_G];
    OK(mojolearn_estimator_attribute("GARCH", state, "conditional_volatility_", vol, (int64_t)sizeof vol,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r == FX_S && c == FX_G && fx_finite(vol, FX_S * FX_G), "GARCH.conditional_volatility_ %lld x %lld",
          (long long)r, (long long)c);
    float loglik[FX_S];
    OK(mojolearn_estimator_attribute("GARCH", state, "loglikelihood_", loglik, (int64_t)sizeof loglik,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r * c == FX_S && fx_finite(loglik, FX_S), "GARCH.loglikelihood_");
    int64_t iters[FX_S];
    OK(mojolearn_estimator_attribute("GARCH", state, "n_iter_", iters, (int64_t)sizeof iters, MOJOLEARN_DTYPE_I64, &r, &c,
                                     &t));
    CHECK(r * c == FX_S && iters[0] >= 0 && iters[1] >= 0, "GARCH.n_iter_");
    if (column_mode == MOJOLEARN_MODE_IDENTICAL) {
        int64_t family2 = -1, again = 0;
        OK(mojolearn_estimator_new_named("GARCH", 1, mk, mkk, mnn, NULL, mt, NULL, &family2, &again));
        OK(fx_fit(family2, again, y, FX_S, FX_G, 1, hk, ints, hn, hi, NULL));
        float b3[FX_S * 3];
        OK(fx_int1(family2, again, 0, "horizon", 3, b3, FX_S, 3));
        CHECK(memcmp(three, b3, sizeof b3) == 0, "GARCH: two fits of one series gave two forecasts");
        char da[65], db[65];
        (void)digest_or_refused("GARCH", family, state, da);
        (void)digest_or_refused("GARCH", family2, again, db);
        OK(mojolearn_member_free(family2, again));
    }
    REFUSED(fx_fit(family, state, y, FX_S, 5, 0, NULL, NULL, NULL, NULL, NULL), "GARCH.fit of 5 observations");
    EXPECT_TEXT("GARCH: each series needs at least 10 observations");
    float bad[FX_S * FX_G];
    memcpy(bad, y, sizeof bad);
    bad[7] = NAN;
    REFUSED(fx_fit(family, state, bad, FX_S, FX_G, 0, NULL, NULL, NULL, NULL, NULL), "GARCH.fit of a NaN");
    EXPECT_TEXT("GARCH: y holds a non-finite value");
    OK(mojolearn_member_free(family, state));
    /* the construction rules (forecast_initialize_pyapi_pack.mojo:72-84) */
    const char *ok3[3] = {"p", "o", "q"};
    const int64_t ik3[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double zero3[3] = {0, 0, 0};
    int64_t izero3[3] = {0, 0, 0};
    REFUSED(mojolearn_estimator_new_named("GARCH", 3, ok3, ik3, zero3, izero3, NULL, NULL, &family, &state),
            "GARCH(p=0, o=0, q=0)");
    EXPECT_TEXT("ValueError: GARCH: p, o, q >= 0 with at least one term");
    double gjr[3] = {0, 1, 1};
    int64_t igjr[3] = {0, 1, 1};
    REFUSED(mojolearn_estimator_new_named("GARCH", 3, ok3, ik3, gjr, igjr, NULL, NULL, &family, &state),
            "GARCH(p=0, o=1, q=1)");
    EXPECT_TEXT("ValueError: GARCH: o > 0 needs p > 0 (arch refuses it too)");
    const char *ar[1] = {"AR"};
    REFUSED(mojolearn_estimator_new_named("GARCH", 1, mk, mkk, mnn, NULL, ar, NULL, &family, &state), "GARCH(mean='AR')");
    EXPECT_TEXT("NotImplementedError: GARCH: mean must be Constant or Zero");
    const char *pk[1] = {"power"};
    int64_t pkk[1] = {MOJOLEARN_VALUE_FLOAT};
    double pnn[1] = {3.0};
    REFUSED(mojolearn_estimator_new_named("GARCH", 1, pk, pkk, pnn, NULL, NULL, NULL, &family, &state),
            "GARCH(power=3.0)");
    EXPECT_TEXT("NotImplementedError: GARCH: power != 2 is not implemented");
}

/* a PREDICT with TWO outputs (the method's dst and its second output), both rows x cols float32 */
static int64_t fx_call2(int64_t family, int64_t state, int64_t query1, int64_t n, const char *const *keys,
                        const int64_t *kinds, const double *numbers, const int64_t *integers, float *dst, float *second,
                        int64_t rows, int64_t cols) {
    void *dsts[2] = {dst, second};
    int64_t ranks[2] = {2, 2};
    int64_t shape[2] = {rows, cols};
    const int64_t *shapes[2] = {shape, shape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t result = -1;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       0, NULL, 0, MOJOLEARN_DTYPE_F32, n, keys, kinds, numbers, integers, NULL, NULL,
                                       NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, query1, NULL,
                                       &result);
}

/* a deterministic standard normal stream (a 64-bit LCG and Box-Muller): input data only, never an expectation */
static double fx_normal(uint64_t *s) {
    double u[2];
    for (int k = 0; k < 2; k++) {
        *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
        u[k] = ((double)(*s >> 11) + 0.5) / 9007199254740992.0;
    }
    return sqrt(-2.0 * log(u[0])) * cos(2.0 * FX_PI * u[1]);
}

/* GARCH(p, o, q) with Student's t errors (dist='t', NEW word 5; audit-p3-n-fcst over lane audit-new-finance's
 * likelihood). Expectations from the mathematics: the standardized t density tends to the normal as nu grows, so on
 * normal data the fitted nu is large and the t fit's maximized log-likelihood is the normal fit's to within 0.01 per
 * observation (the t fit can only gain the likelihood-ratio half chi-square of one extra parameter, a few units, and
 * the bound nu <= 500 costs O(n / nu)); nu lies inside arch's bounds [2.05, 500] (sequence/garch.mojo); params_ gains
 * nu as its last column (arch's order). arch's spellings are lower-cased ('T' is 't'); skew-t is refused in
 * sequence/xseq_forecast_run.mojo `forecast_run_garch_dist_code`'s words, an unknown name in arch's. */
static void fx_garch_t_case(void) {
    enum { N = 1000 };
    static float y[N];
    uint64_t seed = 12345;
    for (int i = 0; i < N; i++) y[i] = (float)fx_normal(&seed);
    const char *dk[1] = {"dist"};
    int64_t dkk[1] = {MOJOLEARN_VALUE_TEXT};
    double dnn[1] = {0};
    const char *normal[1] = {"normal"}, *student[1] = {"T"};
    int64_t family = -1, sn = 0, st = 0, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_new_named("GARCH", 1, dk, dkk, dnn, NULL, normal, NULL, &family, &sn));
    OK(fx_fit(family, sn, y, 1, N, 0, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_estimator_new_named("GARCH", 1, dk, dkk, dnn, NULL, student, NULL, &family, &st));
    OK(fx_fit(family, st, y, 1, N, 0, NULL, NULL, NULL, NULL, NULL));
    float pn[4], pt[5], ln = 0.0f, lt = 0.0f;
    OK(mojolearn_estimator_attribute("GARCH", sn, "params_", pn, (int64_t)sizeof pn, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r == 1 && c == 4, "GARCH(dist='normal').params_ %lld x %lld", (long long)r, (long long)c);
    OK(mojolearn_estimator_attribute("GARCH", st, "params_", pt, (int64_t)sizeof pt, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r == 1 && c == 5, "GARCH(dist='t').params_ %lld x %lld (mu, omega, alpha, beta, nu)", (long long)r,
          (long long)c);
    CHECK(pt[4] >= 2.05f && pt[4] <= 500.0f, "GARCH(dist='t') nu %g outside arch's bounds", pt[4]);
    OK(mojolearn_estimator_attribute("GARCH", sn, "loglikelihood_", &ln, (int64_t)sizeof ln, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    OK(mojolearn_estimator_attribute("GARCH", st, "loglikelihood_", &lt, (int64_t)sizeof lt, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    CHECK(isfinite(lt) && fabs((double)lt - ln) <= 0.01 * N,
          "GARCH on normal data: the t fit's log-likelihood %g is not the normal fit's %g (nu %g)", lt, ln, pt[4]);
    float fc[3];
    OK(fx_int1(family, st, 0, "horizon", 1, fc, 1, 1));
    CHECK(isfinite(fc[0]) && fc[0] > 0.0f, "GARCH(dist='t').forecast(1) %g", fc[0]);
    OK(mojolearn_member_free(family, sn));
    OK(mojolearn_member_free(family, st));
    const char *skew[1] = {"skewt"}, *laplace[1] = {"laplace"};
    REFUSED(mojolearn_estimator_new_named("GARCH", 1, dk, dkk, dnn, NULL, skew, NULL, &family, &st), "GARCH(dist='skewt')");
    EXPECT_TEXT("NotImplementedError: GARCH: dist='skewt' is not implemented (served: 'normal', 'gaussian', 't', "
                "'studentst')");
    REFUSED(mojolearn_estimator_new_named("GARCH", 1, dk, dkk, dnn, NULL, laplace, NULL, &family, &st),
            "GARCH(dist='laplace')");
    EXPECT_TEXT("ValueError: Unknown model type in dist");
    const char *pk[1] = {"power"};
    int64_t pkk[1] = {MOJOLEARN_VALUE_FLOAT};
    double nan1[1] = {NAN};
    REFUSED(mojolearn_estimator_new_named("GARCH", 1, pk, pkk, nan1, NULL, NULL, NULL, &family, &st), "GARCH(power=nan)");
    EXPECT_TEXT("NotImplementedError: GARCH: power != 2 is not implemented");
}

/* GARCH simulation (XS_GARCH_SIMULATE, sequence/garch_sim_impl.mojo). Data: a GARCH(1,1) path (omega 0.1, alpha 0.1,
 * beta 0.8, normal shocks). Expectations from the mathematics, with the FITTED params_ (mu, omega, alpha, beta):
 *   simulate: the values' variance about mu is the unconditional omega / (1 - alpha - beta) (a stationary GARCH's;
 *     4 paths of 20000 after a 500-step burn: within 15%), every volatility finite and positive; the same seed gives
 *     the same paths (one pure function of seed, stream and step);
 *   forecast(method='simulation'): step 1 is known at the end of the fit (sigma2_{T+1} from the fitted end state),
 *     so every path's step-1 variance and their mean are the analytic forecast's (float32 tolerance); at step 5 the
 *     mean of 4000 paths is the analytic E[sigma2_{T+5}] (the GARCH variance recursion is linear in expectation)
 *     within 10%. */
static void fx_garch_sim_case(void) {
    enum { N = 2000, NOBS = 20000, SIMS = 4 };
    static float y[N];
    uint64_t seed = 777;
    double var = 1.0, e = 0.0;
    for (int i = 0; i < N; i++) {
        var = 0.1 + 0.1 * e * e + 0.8 * var;
        e = sqrt(var) * fx_normal(&seed);
        y[i] = (float)e;
    }
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_new_named("GARCH", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    const char *hk[1] = {"horizon"};
    const int64_t ints[1] = {MOJOLEARN_VALUE_INT};
    double hn[1] = {5};
    int64_t hi[1] = {5};
    OK(fx_fit(family, state, y, 1, N, 1, hk, ints, hn, hi, NULL));
    float p[4];
    OK(mojolearn_estimator_attribute("GARCH", state, "params_", p, (int64_t)sizeof p, MOJOLEARN_DTYPE_F32, &r, &c, &t));
    double persistence = (double)p[2] + p[3];
    CHECK(persistence < 1.0, "GARCH fitted persistence %g (alpha %g, beta %g) on a stationary path", persistence, p[2],
          p[3]);
    static float values[SIMS * NOBS], vol[SIMS * NOBS], again[SIMS * NOBS];
    const char *sk[3] = {"nobs", "simulations", "seed"};
    const int64_t skk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double snn[3] = {NOBS, SIMS, 7};
    int64_t sii[3] = {NOBS, SIMS, 7};
    OK(fx_call2(family, state, 2, 3, sk, skk, snn, sii, values, vol, SIMS, NOBS));
    double sum = 0.0;
    int finite = 1;
    for (int i = 0; i < SIMS * NOBS; i++) {
        double d = (double)values[i] - p[0];
        sum += d * d;
        finite = finite && isfinite(values[i]) && isfinite(vol[i]) && vol[i] > 0.0f;
    }
    double uncond = (double)p[1] / (1.0 - persistence);
    CHECK(finite, "GARCH.simulate: a value or volatility is not finite and positive");
    CHECK(fabs(sum / (SIMS * NOBS) / uncond - 1.0) <= 0.15, "GARCH.simulate variance %g, omega / (1 - persistence) %g",
          sum / (SIMS * NOBS), uncond);
    OK(fx_call(family, state, 2, 3, sk, skk, snn, sii, NULL, NULL, 0, 0, again, SIMS, NOBS));
    CHECK(memcmp(values, again, sizeof values) == 0, "GARCH.simulate: one seed gave two path sets");
    REFUSED(fx_call(family, state, 2, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, again, SIMS, NOBS),
            "GARCH.simulate()");
    EXPECT_TEXT("TypeError: GARCH.simulate() missing 1 required positional argument: 'nobs'");
    /* forecast(5, method='Simulation', simulations=4000, seed=3) against the analytic forecast(5) */
    float analytic[5], simulated[5];
    OK(fx_int1(family, state, 0, "horizon", 5, analytic, 1, 5));
    const char *fk[4] = {"horizon", "method", "simulations", "seed"};
    const int64_t fkk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double fnn[4] = {5, 0, 4000, 3};
    int64_t fii[4] = {5, 0, 4000, 3};
    const char *ftt[4] = {NULL, "Simulation", NULL, NULL};
    OK(fx_call(family, state, 0, 4, fk, fkk, fnn, fii, ftt, NULL, 0, 0, simulated, 1, 5));
    CHECK(fx_close(analytic[0], simulated[0], 1e-4), "GARCH simulated step-1 variance %g, analytic %g", simulated[0],
          analytic[0]);
    CHECK(fabs((double)simulated[4] / analytic[4] - 1.0) <= 0.10, "GARCH simulated step-5 variance %g, analytic %g",
          simulated[4], analytic[4]);
    const char *boot[4] = {NULL, "bootstrap", NULL, NULL};
    REFUSED(fx_call(family, state, 0, 4, fk, fkk, fnn, fii, boot, NULL, 0, 0, simulated, 1, 5),
            "GARCH.forecast(method='bootstrap')");
    EXPECT_TEXT("NotImplementedError: GARCH: forecast method='bootstrap' is not implemented (served: 'analytic', "
                "'simulation')");
    double zero[4] = {0, 0, 4000, 3};
    int64_t izero[4] = {0, 0, 4000, 3};
    REFUSED(fx_call(family, state, 0, 4, fk, fkk, zero, izero, ftt, NULL, 0, 0, simulated, 1, 0),
            "GARCH.forecast(0, method='simulation')");
    EXPECT_TEXT("ValueError: horizon must be an integer >= 1.");
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ VAR */

static void fx_var_case(void) {
    static double endog[FX_V * 2];
    for (int t = 0; t < FX_V; t++) {
        endog[t * 2] = sin(0.3 * t) + 0.05 * t;
        endog[t * 2 + 1] = cos(0.2 * t) + 0.5 * (t > 0 ? endog[(t - 1) * 2] : 0.0) + 0.1 * sin(1.7 * t);
    }
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(fx_new_endog("VAR", endog, FX_V, 2, 0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    float fc[3 * 2];
    static float hist[FX_V * 2];
    for (int i = 0; i < FX_V * 2; i++) hist[i] = (float)endog[i];
    const char *sk0[1] = {"steps"};
    const int64_t ik0[1] = {MOJOLEARN_VALUE_INT};
    double sn0[1] = {3};
    int64_t si0[1] = {3};
    REFUSED(fx_call(family, state, 0, 1, sk0, ik0, sn0, si0, NULL, hist, FX_V, 2, fc, 3, 2), "VAR forecast before fit");
    EXPECT_TEXT("AttributeError: 'VAR' object has no attribute 'forecast'");
    REFUSED(mojolearn_estimator_attribute("VAR", state, "params", NULL, 0, -1, &r, &c, &t), "VAR.params before fit");
    EXPECT_TEXT("AttributeError: 'VAR' object has no attribute 'params'");
    /* neqs before a fit: Python's VAR sets it at construction (forecast_matrix_pyapi_door.mojo:94) */
    CHECK(attr_i64("VAR", state, "neqs") == 2, "VAR.neqs before fit");
    /* a vector endog: refused at construction in the door's words (:88-89) */
    {
        int64_t f2 = -1, s2 = 0;
        REFUSED(fx_new_endog("VAR", endog, FX_V, 0, 0, NULL, NULL, NULL, NULL, NULL, &f2, &s2), "VAR(vector endog)");
        EXPECT_TEXT("ValueError: VAR: endog must be (n_obs, n_variables)");
    }
    const char *mk[1] = {"maxlags"};
    const int64_t ints[1] = {MOJOLEARN_VALUE_INT};
    double mn[1] = {2};
    int64_t mi[1] = {2};
    OK(fx_fit(family, state, NULL, 0, 0, 1, mk, ints, mn, mi, NULL));
    float params[5 * 2], coefs[4 * 2], intercept[2];
    OK(mojolearn_estimator_attribute("VAR", state, "params", params, (int64_t)sizeof params, MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    CHECK(r == 5 && c == 2, "VAR.params %lld x %lld (1 + 2 x 2 rows, 2 columns)", (long long)r, (long long)c);
    OK(mojolearn_estimator_attribute("VAR", state, "coefs", coefs, (int64_t)sizeof coefs, MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    OK(mojolearn_estimator_attribute("VAR", state, "intercept", intercept, (int64_t)sizeof intercept,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    for (int a = 0; a < 2; a++) {
        CHECK(intercept[a] == params[a], "VAR.intercept[%d] is not params[0][%d]", a, a);
        for (int i = 0; i < 2; i++)
            for (int cc = 0; cc < 2; cc++)
                CHECK(coefs[(i * 2 + a) * 2 + cc] == params[(1 + i * 2 + cc) * 2 + a], "VAR.coefs[%d][%d][%d]", i, a, cc);
    }
    static float resid[FX_V * 2], fitted[FX_V * 2];
    OK(mojolearn_estimator_attribute("VAR", state, "resid", resid, (int64_t)sizeof resid, MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    CHECK(r == FX_V - 2 && c == 2, "VAR.resid %lld x %lld", (long long)r, (long long)c);
    OK(mojolearn_estimator_attribute("VAR", state, "fittedvalues", fitted, (int64_t)sizeof fitted, MOJOLEARN_DTYPE_F32,
                                     &r, &c, &t));
    for (int i = 0; i < (FX_V - 2) * 2; i++)
        CHECK(fx_close(hist[2 * 2 + i], (double)fitted[i] + resid[i], 1e-5), "VAR fittedvalues + resid != endog[2:]");
    CHECK(attr_i64("VAR", state, "k_ar") == 2, "VAR.k_ar");
    CHECK(attr_i64("VAR", state, "k_trend") == 1, "VAR.k_trend");
    CHECK(attr_i64("VAR", state, "neqs") == 2, "VAR.neqs");
    CHECK(attr_i64("VAR", state, "nobs") == FX_V - 2, "VAR.nobs");
    CHECK(attr_i64("VAR", state, "df_resid") == FX_V - 2 - 5, "VAR.df_resid");
    /* VARResults.forecast(y, steps=3) from the history X */
    const char *sk[1] = {"steps"};
    double sn[1] = {3};
    int64_t si[1] = {3};
    OK(fx_call(family, state, 0, 1, sk, ints, sn, si, NULL, hist, FX_V, 2, fc, 3, 2));
    CHECK(fx_finite(fc, 6), "VAR.forecast(y, 3) is not finite");
    REFUSED(fx_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, hist, FX_V, 2, fc, 3, 2), "VAR.forecast(y)");
    EXPECT_TEXT("TypeError: VARResults.forecast() missing 1 required positional argument: 'steps'");
    REFUSED(fx_call(family, state, 0, 1, sk, ints, sn, si, NULL, hist, 1, 2, fc, 3, 2), "VAR.forecast of 1 history row");
    EXPECT_TEXT("ValueError: VAR forecast requires nonnegative steps and sufficient history columns/rows");
    /* the fit's refusals (forecast_matrix_pyapi_door.mojo:162-172) */
    double big[1] = {FX_V};
    int64_t ibig[1] = {FX_V};
    REFUSED(fx_fit(family, state, NULL, 0, 0, 1, mk, ints, big, ibig, NULL), "VAR.fit(maxlags=40)");
    EXPECT_TEXT("ValueError: VAR.fit needs a matrix with 0 <= maxlags < observations");
    const char *tk[1] = {"trend"};
    const int64_t texts1[1] = {MOJOLEARN_VALUE_TEXT};
    double tn[1] = {0};
    const char *ct[1] = {"ct"};
    REFUSED(fx_fit(family, state, NULL, 0, 0, 1, tk, texts1, tn, NULL, ct), "VAR.fit(trend='ct')");
    EXPECT_TEXT("NotImplementedError: VAR.fit: only trends 'c' and 'n' are implemented");
    const char *mek[1] = {"method"};
    const char *gls[1] = {"gls"};
    REFUSED(fx_fit(family, state, NULL, 0, 0, 1, mek, texts1, tn, NULL, gls), "VAR.fit(method='gls')");
    EXPECT_TEXT("ValueError: VAR.fit: method must be 'ols'");
    const char *ick[1] = {"ic"};
    const char *aic[1] = {"aic"};
    REFUSED(fx_fit(family, state, NULL, 0, 0, 1, ick, texts1, tn, NULL, aic), "VAR.fit(ic='aic')");
    EXPECT_TEXT("NotImplementedError: VAR.fit: information-criterion order selection is not implemented");
    OK(mojolearn_member_free(family, state));
    /* a rank-deficient design: the second variable twice the first */
    static double twice[FX_V * 2];
    for (int i = 0; i < FX_V; i++) {
        twice[i * 2] = endog[i * 2];
        twice[i * 2 + 1] = 2.0 * endog[i * 2];
    }
    OK(fx_new_endog("VAR", twice, FX_V, 2, 0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    REFUSED(fx_fit(family, state, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL), "VAR.fit of a rank-deficient design");
    fx_expect_prefix("LinAlgError: VAR.fit: the lagged design is rank deficient (Cholesky pivot of column ");
    OK(mojolearn_member_free(family, state));
    const char *ek[1] = {"exog"};
    const int64_t eints[1] = {MOJOLEARN_VALUE_INT};
    double en[1] = {1};
    int64_t ei[1] = {1};
    REFUSED(fx_new_endog("VAR", endog, FX_V, 2, 1, ek, eints, en, ei, NULL, &family, &state), "VAR(exog=1)");
    EXPECT_TEXT("NotImplementedError: VAR: exog is not implemented");
}

/* ------------------------------------------------------------------ STL */

static void fx_stl_case(void) {
    static double endog[FX_P];
    for (int t = 0; t < FX_P; t++) endog[t] = 10.0 + 0.05 * t + sin(2.0 * FX_PI * t / 12.0);
    const char *pk[1] = {"period"};
    const int64_t ints[1] = {MOJOLEARN_VALUE_INT};
    double pn[1] = {12};
    int64_t pi[1] = {12};
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(fx_new_endog("STL", endog, FX_P, 0, 1, pk, ints, pn, pi, NULL, &family, &state));
    /* Python's STL has `seasonal` before a fit: the setting (get_param); the component is DecomposeResult's */
    REFUSED(mojolearn_estimator_attribute("STL", state, "seasonal", NULL, 0, -1, &r, &c, &t), "STL.seasonal before fit");
    EXPECT_TEXT("AttributeError: mojolearn core C API: STL.seasonal is DecomposeResult.seasonal (the component), made "
                "by fit(); the setting seasonal is read with mojolearn_estimator_get_param");
    /* config before a fit (Python's property reads the normalized settings `_stl_initialize` stored, key order of
     * forecast_matrix_pyapi_door.mojo:297): period 12, seasonal 7, seasonal_deg 1, seasonal_jump 1, trend = the
     * smallest odd integer >= 1.5 * 12 / (1 - 1.5 / 7) = 22.9 -> 23 (statsmodels' default), trend_deg 1, trend_jump 1,
     * low_pass = the smallest odd integer > 12 = 13, low_pass_deg 1, low_pass_jump 1, robust False -> 0 */
    {
        int64_t config[11];
        const int64_t want[11] = {12, 7, 1, 1, 23, 1, 1, 13, 1, 1, 0};
        OK(mojolearn_estimator_attribute("STL", state, "config", config, (int64_t)sizeof config, MOJOLEARN_DTYPE_I64,
                                         &r, &c, &t));
        CHECK(r * c == 11, "STL.config holds %lld values", (long long)(r * c));
        for (int i = 0; i < 11; i++) CHECK(config[i] == want[i], "STL.config[%d] %lld, want %lld", i,
                                           (long long)config[i], (long long)want[i]);
    }
    OK(fx_fit(family, state, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL));
    static float observed[FX_P], season[FX_P], trend[FX_P], resid[FX_P], weights[FX_P];
    const char *names[5] = {"observed", "seasonal", "trend", "resid", "weights"};
    float *into[5] = {observed, season, trend, resid, weights};
    for (int a = 0; a < 5; a++) {
        OK(mojolearn_estimator_attribute("STL", state, names[a], into[a], (int64_t)sizeof observed, MOJOLEARN_DTYPE_F32,
                                         &r, &c, &t));
        CHECK(r * c == FX_P, "STL.%s holds %lld values", names[a], (long long)(r * c));
    }
    for (int i = 0; i < FX_P; i++) {
        CHECK(observed[i] == (float)endog[i], "STL.observed[%d] is not the input", i);
        CHECK(fx_close(observed[i], (double)season[i] + trend[i] + resid[i], 1e-5), "STL components do not add up at %d",
              i);
        CHECK(weights[i] == 1.0f, "STL.weights[%d] %g of a non-robust fit", i, weights[i]);
    }
    OK(mojolearn_member_free(family, state));
    /* the construction rules (forecast_matrix_pyapi_door.mojo:239-263); an endog with no observation is refused at
     * construction, before the period checks (:239-240; SHARED NEED C of audit-p3-n-fcst lends endog to NEW) */
    REFUSED(fx_new_endog("STL", endog, 0, 0, 1, pk, ints, pn, pi, NULL, &family, &state), "STL(empty endog)");
    EXPECT_TEXT("ValueError: STL: endog must be (n_obs,) or (batch_size, n_obs)");
    REFUSED(fx_new_endog("STL", endog, FX_P, 0, 0, NULL, NULL, NULL, NULL, NULL, &family, &state), "STL(endog)");
    EXPECT_TEXT("ValueError: STL: period is required");
    double one[1] = {1};
    int64_t ione[1] = {1};
    REFUSED(fx_new_endog("STL", endog, FX_P, 0, 1, pk, ints, one, ione, NULL, &family, &state), "STL(period=1)");
    EXPECT_TEXT("ValueError: period must be a positive integer >= 2");
    const char *dk[2] = {"period", "seasonal_deg"};
    const int64_t dkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double dn[2] = {12, 2};
    int64_t di[2] = {12, 2};
    REFUSED(fx_new_endog("STL", endog, FX_P, 0, 2, dk, dkk, dn, di, NULL, &family, &state), "STL(seasonal_deg=2)");
    EXPECT_TEXT("ValueError: STL smoother degrees must be 0 or 1");
    const char *sk[2] = {"period", "seasonal"};
    const int64_t skk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
    double sn[2] = {12, 1.5};
    int64_t si[2] = {12, 0};
    REFUSED(fx_new_endog("STL", endog, FX_P, 0, 2, sk, skk, sn, si, NULL, &family, &state), "STL(seasonal=1.5)");
    EXPECT_TEXT("ZeroDivisionError: STL default trend smoother has a zero denominator");
    /* robust=True: the weights are robustness weights in [0, 1] */
    const char *rk[2] = {"period", "robust"};
    const int64_t rkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
    double rn[2] = {12, 1};
    int64_t ri[2] = {12, 1};
    OK(fx_new_endog("STL", endog, FX_P, 0, 2, rk, rkk, rn, ri, NULL, &family, &state));
    OK(fx_fit(family, state, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL));
    OK(mojolearn_estimator_attribute("STL", state, "weights", weights, (int64_t)sizeof weights, MOJOLEARN_DTYPE_F32, &r,
                                     &c, &t));
    for (int i = 0; i < FX_P; i++) CHECK(weights[i] >= 0.0f && weights[i] <= 1.0f, "STL robust weight %g", weights[i]);
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ ExponentialSmoothing */

static void fx_hw_case(void) {
    static double endog[FX_S * FX_P];
    for (int s = 0; s < FX_S; s++)
        for (int t = 0; t < FX_P; t++)
            endog[s * FX_P + t] = 20.0 + s + 0.1 * t + 3.0 * sin(2.0 * FX_PI * t / 12.0 + 0.3 * s);
    const char *k3[3] = {"seasonal_periods", "ts_num", "initialization_method"};
    const int64_t kk3[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double nn3[3] = {12, FX_S, 0};
    int64_t ii3[3] = {12, FX_S, 0};
    const char *tt3[3] = {NULL, NULL, "heuristic"};
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(fx_new_endog("ExponentialSmoothing", endog, FX_S, FX_P, 3, k3, kk3, nn3, ii3, tt3, &family, &state));
    float fc[6 * FX_S];
    REFUSED(fx_int1(family, state, 2, "h", 6, fc, 6, FX_S), "ExponentialSmoothing.forecast(6) before fit");
    EXPECT_TEXT("ValueError: mojolearn ExponentialSmoothing: fit() the model before forecast()");
    REFUSED(mojolearn_estimator_attribute("ExponentialSmoothing", state, "level_", NULL, 0, -1, &r, &c, &t),
            "ExponentialSmoothing.level_ before fit");
    EXPECT_TEXT("AttributeError: ExponentialSmoothing has no fitted component");
    REFUSED(mojolearn_estimator_attribute("ExponentialSmoothing", state, "sse_", NULL, 0, -1, &r, &c, &t),
            "ExponentialSmoothing.sse_ before fit");
    EXPECT_TEXT("AttributeError: ExponentialSmoothing has no such attribute");
    OK(fx_fit(family, state, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL));
    /* forecast(6) (query 1) equals predict(n, n + 6) (_tsa_impl.py:639-640) */
    OK(fx_int1(family, state, 2, "h", 6, fc, 6, FX_S));
    CHECK(fx_finite(fc, 6 * FX_S), "ExponentialSmoothing.forecast(6) is not finite");
    const char *pk[2] = {"start", "end"};
    const int64_t pkk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double pn[2] = {FX_P, FX_P + 6};
    int64_t pi[2] = {FX_P, FX_P + 6};
    float span[6 * FX_S];
    OK(fx_call(family, state, 0, 2, pk, pkk, pn, pi, NULL, NULL, 0, 0, span, 6, FX_S));
    CHECK(memcmp(fc, span, sizeof fc) == 0, "ExponentialSmoothing predict(n, n + 6) differs from forecast(6)");
    /* index=1: column 1 */
    const char *ik[3] = {"start", "end", "index"};
    const int64_t ikk[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double in3[3] = {FX_P, FX_P + 6, 1};
    int64_t ii[3] = {FX_P, FX_P + 6, 1};
    float col[6];
    OK(fx_call(family, state, 0, 3, ik, ikk, in3, ii, NULL, NULL, 0, 0, col, 6, 1));
    for (int j = 0; j < 6; j++) CHECK(col[j] == fc[j * FX_S + 1], "ExponentialSmoothing predict(index=1) step %d", j);
    /* in-sample times from 2 * seasonal_periods on are finite (_tsa_impl.py:636-638) */
    static float inside[(FX_P - 24) * FX_S];
    double an[2] = {24, FX_P};
    int64_t ai[2] = {24, FX_P};
    OK(fx_call(family, state, 0, 2, pk, pkk, an, ai, NULL, NULL, 0, 0, inside, FX_P - 24, FX_S));
    CHECK(fx_finite(inside, (FX_P - 24) * FX_S), "ExponentialSmoothing in-sample predictions are not finite");
    /* score() is sse_; score(index=1) is sse_[1] (query 2) */
    float sse[FX_S], score[FX_S], one;
    OK(mojolearn_estimator_attribute("ExponentialSmoothing", state, "sse_", sse, (int64_t)sizeof sse,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    OK(fx_call(family, state, 3, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, score, FX_S, 1));
    CHECK(memcmp(sse, score, sizeof sse) == 0, "ExponentialSmoothing.score() differs from sse_");
    OK(fx_int1(family, state, 3, "index", 1, &one, 1, 1));
    CHECK(one == sse[1], "ExponentialSmoothing.score(index=1) %g, sse_[1] %g", one, sse[1]);
    /* get_level() (query 3): level_ transposed (the same words, hw_component) */
    static float level[FX_S * (FX_P - 12)], timed[(FX_P - 12) * FX_S];
    OK(mojolearn_estimator_attribute("ExponentialSmoothing", state, "level_", level, (int64_t)sizeof level,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r == FX_S && c == FX_P - 12, "ExponentialSmoothing.level_ %lld x %lld", (long long)r, (long long)c);
    OK(fx_call(family, state, 4, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, timed, FX_P - 12, FX_S));
    for (int s = 0; s < FX_S; s++)
        for (int j = 0; j < FX_P - 12; j++)
            CHECK(timed[j * FX_S + s] == level[s * (FX_P - 12) + j], "get_level()[%d][%d] differs from level_", j, s);
    int32_t iters[FX_S];
    OK(mojolearn_estimator_attribute("ExponentialSmoothing", state, "n_iter_", iters, (int64_t)sizeof iters,
                                     MOJOLEARN_DTYPE_I32, &r, &c, &t));
    CHECK(r * c == FX_S, "ExponentialSmoothing.n_iter_");
    /* refusals in the door's words (bindings/tsa_hw_native_door.mojo:394, 617-620) */
    REFUSED(fx_int1(family, state, 2, "h", 0, fc, 0, FX_S), "ExponentialSmoothing.forecast(0)");
    EXPECT_TEXT("ValueError: mojolearn ExponentialSmoothing: h must be > 0");
    const char *fk[2] = {"h", "index"};
    double fn[2] = {6, FX_S};
    int64_t fi[2] = {6, FX_S};
    REFUSED(fx_call(family, state, 2, 2, fk, pkk, fn, fi, NULL, NULL, 0, 0, col, 6, 1),
            "ExponentialSmoothing.forecast(6, index=2)");
    EXPECT_TEXT("IndexError: mojolearn ExponentialSmoothing: index outside series range");
    double same[2] = {5, 5};
    int64_t isame[2] = {5, 5};
    REFUSED(fx_call(family, state, 0, 2, pk, pkk, same, isame, NULL, NULL, 0, 0, fc, 0, FX_S),
            "ExponentialSmoothing.predict(5, 5)");
    EXPECT_TEXT("ValueError: mojolearn ExponentialSmoothing: need 0 <= start < end (start=5, end=5)");
    OK(mojolearn_member_free(family, state));
    /* ts_num disagreeing with endog, at the fit (tsa_hw_native_door.mojo:147-148) */
    double three[3] = {12, 3, 0};
    int64_t ithree[3] = {12, 3, 0};
    OK(fx_new_endog("ExponentialSmoothing", endog, FX_S, FX_P, 3, k3, kk3, three, ithree, tt3, &family, &state));
    REFUSED(fx_fit(family, state, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL), "ExponentialSmoothing(ts_num=3).fit()");
    EXPECT_TEXT("ValueError: mojolearn ExponentialSmoothing: initialized series count disagrees with data");
    OK(mojolearn_member_free(family, state));
    const char *sk[1] = {"seasonal"};
    const int64_t skk[1] = {MOJOLEARN_VALUE_TEXT};
    double sn[1] = {0};
    const char *st[1] = {"cubic"};
    REFUSED(fx_new_endog("ExponentialSmoothing", endog, FX_S, FX_P, 1, sk, skk, sn, NULL, st, &family, &state),
            "ExponentialSmoothing(seasonal='cubic')");
    EXPECT_TEXT("ValueError: mojolearn ExponentialSmoothing: seasonal must be additive/add or multiplicative/mul");
    const char *tk[1] = {"ts_num"};
    const int64_t tkk[1] = {MOJOLEARN_VALUE_FLOAT};
    double tn[1] = {1.5};
    REFUSED(fx_new_endog("ExponentialSmoothing", endog, FX_S, FX_P, 1, tk, tkk, tn, NULL, NULL, &family, &state),
            "ExponentialSmoothing(ts_num=1.5)");
    EXPECT_TEXT("TypeError: mojolearn ExponentialSmoothing: ts_num must be int");
}

/* ------------------------------------------------------------------ the two once refused by name, now served */

/* lane sfix-ts: AutoARIMA (lane P3-N-AUTOARIMA, FORECAST_X kind 7) and ProphetForecaster (lane P3-N-PROPHET, kind 8)
 * are SERVED since pass3-b2 (their schema entries carry no c_pending; smoke_p3autoarima.h and smoke_p3prophet.h test
 * them whole): the refusal by name this part expected is gone, so both construct in the family and free */
static void fx_pending_case(void) {
    static double endog[FX_P];
    for (int t = 0; t < FX_P; t++) endog[t] = 1.0 + 0.1 * t;
    int64_t family = -1, state = 0;
    OK(fx_new_endog("AutoARIMA", endog, 1, FX_P, 0, NULL, NULL, NULL, NULL, NULL, &family, &state));  /* 1 x FX_P */
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_X, "AutoARIMA family %lld", (long long)family);
    OK(mojolearn_member_free(family, state));
    family = -1;
    state = 0;
    OK(mojolearn_estimator_new_named("ProphetForecaster", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_X, "ProphetForecaster family %lld", (long long)family);
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3fcstx(void) {
    fx_croston_case();
    fx_garch_case();
    fx_garch_t_case();
    fx_garch_sim_case();
    fx_var_case();
    fx_stl_case();
    fx_hw_case();
    fx_pending_case();
}

#endif /* MOJOLEARN_SMOKE_P3FCSTX_H */
