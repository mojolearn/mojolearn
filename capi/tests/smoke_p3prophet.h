/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3prophet.h: ProphetForecaster (FORECAST_X kind 8) FROM PLAIN C (lane P3-N-PROPHET, 2026-12-06;
 * sequence/prophet_member_form.mojo; its schema entry in core/schema/forecast_x.json). Included by
 * capi/tests/capi_smoke.c just before main() (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT and last_error) and
 * called after smoke_p3fcstx():
 *
 *     #include "smoke_p3prophet.h"    (before int main)
 *     smoke_p3prophet();              (after smoke_p3fcstx(); in main)
 *
 * The estimator is made BY NAME and fitted on series this file builds. Expectations come from the Python source
 * (file:line beside each) or are properties of the model; no number is invented:
 *
 *   structure     bindings/mojolearn/tests/test_x_sequence_prophet.py `test_recovers_structure` (a trend break, a
 *                 weekly cycle and a holiday effect on 200 daily points from day 18000): the in-sample forecast is
 *                 within a mean 0.3 of y, a 14-day future forecast is finite, and a batch [y, 2y] fits series 0 with
 *                 params_ EQUAL to the one-series fit's (the test's assert_array_equal). The noise there is numpy's
 *                 generator; here a fixed 0.1 * sin(12.9 i) of the same size.
 *   time forms    t as float32 days and t as datetime64[ns] nanoseconds (MOJOLEARN_DTYPE_DATETIME_NS, SHARED NEED X2)
 *                 give the SAME params_ bits as float64 days (the RUN's day conversion: float64 copied, ns / 86400e9,
 *                 sequence/prophet_prep.mojo:95-102; these days are exact in every form).
 *   linear trend  all seasonalities off: a pure line y = 3 + 0.05 t is extrapolated 10 days ahead within PR_TOL =
 *                 2e-3 of max|y|. The bound (audit-p3-n-prophet; the lane's 2% was its own): the line is exactly
 *                 in the model class (trend k t + m, every changepoint delta 0, which the Laplace prior favours), so
 *                 prophet's MAP reproduces it to its optimizer's tolerance; the test module's documented parity with
 *                 prophet is 1e-3 of max|y| (bindings/mojolearn/tests/test_x_sequence_prophet.py:3-5); PR_TOL is that
 *                 parity plus an equal margin for prophet's own error.
 *   weekly        an additive weekly cycle on a flat level (the automatic weekly seasonality: span >= 14 days at
 *                 daily spacing, _x_sequence_prophet.py:28-31, order 3, which spans these two harmonics) is
 *                 recovered in sample within PR_TOL of max|y| (the same argument: exactly in the model class);
 *                 `seasonalities` is Python's dict as items: 'weekly', then (7, 3, 10).
 *   orientation   predict writes Python's (batch_size, n_times) and the sizing call answers it; objective_ / n_iter_
 *                 are info_'s columns; weekly_seasonality=None is refused at the fit in int()'s words, and not when
 *                 add_seasonality('weekly') came first (audit-p3-n-prophet).
 *   add_seasonality  (bindings/prophet_lifecycle_pyapi_pack.mojo:94-128) a custom record before fit joins the table
 *                 first and widens params_ by 2 * order; its refusals; a change after fit is refused at predict
 *                 (sequence/xseq_prophet_run.mojo:204-209).
 *   refusals      growth / seasonality_mode (prophet_lifecycle_pyapi_pack.mojo:72-75), predict before fit
 *                 (xseq_prophet_native_door.mojo:267), t unsorted and length mismatch (xseq_prophet_run.mojo:87-125),
 *                 holidays missing at predict (:194-196), trend_ before a predict.
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3PROPHET_H
#define MOJOLEARN_SMOKE_P3PROPHET_H

enum { PR_N = 200, PR_F = 14, PR_L = 100, PR_W = 70 };
#define PR_PI 3.14159265358979323846
/* the tolerance of the two exactly-representable cases, as a fraction of max|y| (module note) */
#define PR_TOL 2e-3

/* a construction by name with up to 4 values */
static int64_t pr_new(int64_t n, const char *const *keys, const int64_t *kinds, const double *numbers,
                      const int64_t *integers, const char *const *texts, int64_t *family, int64_t *state) {
    return mojolearn_estimator_new_named("ProphetForecaster", n, keys, kinds, numbers, integers, texts, NULL, family,
                                         state);
}

/* yearly, weekly and daily seasonality all False (a pure trend) */
static int64_t pr_new_no_seasons(int64_t *family, int64_t *state) {
    const char *k[3] = {"yearly_seasonality", "weekly_seasonality", "daily_seasonality"};
    const int64_t kk[3] = {MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_BOOL};
    const double nn[3] = {0, 0, 0};
    const int64_t ii[3] = {0, 0, 0};
    return pr_new(3, k, kk, nn, ii, NULL, family, state);
}

/* fit(t, y, holidays=hol): t n_t values of t_dtype (one column), y rows series x cols observations float32, hol
 * hol_count doubles (n_t x 1) or NULL */
static int64_t pr_fit(int64_t family, int64_t state, const void *t, int64_t n_t, int64_t t_dtype, const float *y,
                      int64_t rows, int64_t cols, const double *hol, int64_t hol_count) {
    const char *k[1] = {"holidays"};
    const int64_t kk[1] = {MOJOLEARN_VALUE_ARRAY};
    const double nn[1] = {1.0};
    const int64_t ii[1] = {hol_count};
    const double *uu[1] = {hol};
    return mojolearn_member_fit(family, state, t, n_t, 1, t_dtype, y, rows, cols, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, hol ? 1 : 0, k, kk, nn, ii, NULL, uu);
}

/* predict(t, holidays=hol) into dst of rows x cols float32 */
static int64_t pr_predict_shaped(int64_t family, int64_t state, const double *t, int64_t m, const double *hol,
                                 int64_t hol_count, float *dst, int64_t rows, int64_t cols) {
    const char *k[1] = {"holidays"};
    const int64_t kk[1] = {MOJOLEARN_VALUE_ARRAY};
    const double nn[1] = {1.0};
    const int64_t ii[1] = {hol_count};
    const double *uu[1] = {hol};
    void *dsts[1] = {dst};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {rows, cols};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = -1;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, t, m, 1, MOJOLEARN_DTYPE_F64, NULL, 0, 0,
                                       0, NULL, 0, MOJOLEARN_DTYPE_F32, hol ? 1 : 0, k, kk, nn, ii, NULL, uu, NULL, 0,
                                       NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, 0, NULL, &result);
}

/* predict(t, holidays=hol) into dst, series x times float32: Python's (batch_size, n_times) */
static int64_t pr_predict(int64_t family, int64_t state, const double *t, int64_t m, const double *hol,
                          int64_t hol_count, float *dst, int64_t series) {
    return pr_predict_shaped(family, state, t, m, hol, hol_count, dst, series, m);
}

/* add_seasonality(name, period, fourier_order): the PREDICT query 1 (flags = query + 1), no X, no output; `name`
 * NULL passes the number 1 instead of a str */
static int64_t pr_add(int64_t family, int64_t state, const char *name, double period, int64_t order) {
    const char *k[3] = {"name", "period", "fourier_order"};
    const int64_t kk[3] = {name ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT,
                           MOJOLEARN_VALUE_INT};
    const double nn[3] = {1.0, period, (double)order};
    const int64_t ii[3] = {1, 0, order};
    const char *tt[3] = {name, NULL, NULL};
    int64_t result = -1;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 3, k, kk, nn, ii, tt, NULL, NULL, 0, NULL,
                                       NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 2, NULL, &result);
}

static int pr_finite(const float *v, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* params_ of a fitted state into dst (cap floats): its row and column count */
static void pr_params(int64_t state, float *dst, int64_t cap, int64_t *rows, int64_t *cols) {
    int64_t t = -1;
    OK(mojolearn_estimator_attribute("ProphetForecaster", state, "params_", dst, cap * (int64_t)sizeof(float),
                                     MOJOLEARN_DTYPE_F32, rows, cols, &t));
}

/* ------------------------------------------------------------------ the structure test, the time forms */

static void pr_structure_case(void) {
    static double t[PR_N], tf[PR_F], hol[PR_N + PR_F];
    static float y[PR_N], y2[2 * PR_N], fit[PR_N], fut[PR_F], t32[PR_N];
    for (int i = 0; i < PR_N + PR_F; i++) hol[i] = (i % 50 == 7) ? 1.0 : 0.0;
    for (int i = 0; i < PR_N; i++) {
        t[i] = 18000.0 + i;
        t32[i] = (float)t[i];
        double trend = i < 100 ? 0.05 * i : 5.0 - 0.02 * (i - 100);
        y[i] = (float)(10.0 + trend + sin(2.0 * PR_PI * i / 7.0) + 3.0 * hol[i] + 0.1 * sin(12.9 * i));
        y2[i] = y[i];
        y2[PR_N + i] = y[i] * 2.0f;
    }
    for (int i = 0; i < PR_F; i++) tf[i] = 18000.0 + PR_N + i;
    int64_t family = -1, state = 0, r = 0, c = 0, dt = -1;
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_X, "ProphetForecaster family %lld", (long long)family);
    /* before a fit (xseq_prophet_native_door.mojo:267; a plain attribute) */
    REFUSED(pr_predict(family, state, t, PR_N, NULL, 0, fit, 1), "ProphetForecaster.predict before fit");
    EXPECT_TEXT("NotFittedError: This ProphetForecaster instance is not fitted yet. Call 'fit' with appropriate "
                "arguments before using predict.");
    REFUSED(mojolearn_estimator_attribute("ProphetForecaster", state, "params_", NULL, 0, -1, &r, &c, &dt),
            "ProphetForecaster.params_ before fit");
    EXPECT_TEXT("AttributeError: 'ProphetForecaster' object has no attribute 'params_'");
    OK(pr_fit(family, state, t, PR_N, MOJOLEARN_DTYPE_F64, y, 1, PR_N, hol, PR_N));
    REFUSED(mojolearn_estimator_attribute("ProphetForecaster", state, "trend_", NULL, 0, -1, &r, &c, &dt),
            "ProphetForecaster.trend_ before predict");
    EXPECT_TEXT("AttributeError: 'ProphetForecaster' object has no attribute 'trend_'");
    OK(pr_predict(family, state, t, PR_N, hol, PR_N, fit, 1));
    double err = 0.0;
    for (int i = 0; i < PR_N; i++) err += fabs((double)fit[i] - (double)y[i]);
    CHECK(err / PR_N < 0.3, "ProphetForecaster in-sample mean |error| %g (test_x_sequence_prophet.py: < 0.3)",
          err / PR_N);
    OK(mojolearn_estimator_attribute("ProphetForecaster", state, "trend_", NULL, 0, -1, &r, &c, &dt));
    CHECK(r == 1 && c == PR_N, "ProphetForecaster.trend_ %lld x %lld", (long long)r, (long long)c);
    OK(pr_predict(family, state, tf, PR_F, hol + PR_N, PR_F, fut, 1));
    CHECK(pr_finite(fut, PR_F), "ProphetForecaster future forecast is not finite");
    /* the model has holiday columns: predict without them (xseq_prophet_run.mojo:194-196) */
    REFUSED(pr_predict(family, state, tf, PR_F, NULL, 0, fut, 1), "ProphetForecaster.predict without holidays");
    EXPECT_TEXT("ValueError: ProphetForecaster: the model has holiday columns; pass them for t");
    static float p1[4096], p2[8192], p3[4096];
    int64_t r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    pr_params(state, p1, 4096, &r1, &c1);
    CHECK(r1 == 1 && c1 > 3, "ProphetForecaster.params_ %lld x %lld", (long long)r1, (long long)c1);
    /* a batch [y, 2y]: series 0 has the one-series params_ bit for bit */
    int64_t fb = -1, sb = 0;
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &fb, &sb));
    OK(pr_fit(fb, sb, t, PR_N, MOJOLEARN_DTYPE_F64, y2, 2, PR_N, hol, PR_N));
    pr_params(sb, p2, 8192, &r2, &c2);
    CHECK(r2 == 2 && c2 == c1 && memcmp(p1, p2, (size_t)c1 * sizeof(float)) == 0,
          "ProphetForecaster batch params_[0] differ from the one-series fit (%lld x %lld)", (long long)r2,
          (long long)c2);
    /* a batch forecast is series x times, Python's (batch_size, n_times): row 0 is the one-series forecast. The
     * sizing call answers it (audit-p3-n-prophet SHARED NEED X6): out_rows the series, out_cols the times */
    static float fit2[2 * PR_N];
    int64_t orows = -1, ocols = -1, odt = -1;
    OK(mojolearn_member_outputs(fb, sb, MOJOLEARN_OP_PREDICT, 0, PR_N, 1, 0, &orows, &ocols, &odt));
    CHECK(orows == 2 && ocols == PR_N && odt == MOJOLEARN_DTYPE_F32,
          "ProphetForecaster predict sized %lld x %lld (dtype %lld), Python's (2, %d) float32", (long long)orows,
          (long long)ocols, (long long)odt, PR_N);
    OK(pr_predict(fb, sb, t, PR_N, hol, PR_N, fit2, 2));
    int same = 1;
    for (int i = 0; i < PR_N; i++) same = same && fit2[i] == fit[i];
    CHECK(same, "ProphetForecaster batch forecast row 0 differs from the one-series forecast");
    /* the times x series buffer of the lane's form is refused in words (Python's layout only) */
    REFUSED(pr_predict_shaped(fb, sb, t, PR_N, hol, PR_N, fit2, PR_N, 2), "ProphetForecaster predict into times x series");
    EXPECT_TEXT("ValueError: ProphetForecaster.predict writes 2 x 200 float32 values (series x times); the output buffer "
                "is 200 x 2");
    /* objective_ and n_iter_ are info_'s columns 1 and 2 (the door's views, xseq_prophet_native_door.mojo:255-256) */
    static float info2[8], obj2[2];
    int64_t it2[2] = {-1, -1};
    OK(mojolearn_estimator_attribute("ProphetForecaster", sb, "info_", info2, (int64_t)sizeof info2,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &dt));
    CHECK(r == 2 && c == 4, "ProphetForecaster.info_ %lld x %lld", (long long)r, (long long)c);
    OK(mojolearn_estimator_attribute("ProphetForecaster", sb, "objective_", obj2, (int64_t)sizeof obj2,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &dt));
    OK(mojolearn_estimator_attribute("ProphetForecaster", sb, "n_iter_", it2, (int64_t)sizeof it2, MOJOLEARN_DTYPE_I64,
                                     &r, &c, &dt));
    CHECK(obj2[0] == info2[1] && obj2[1] == info2[5] && it2[0] == (int64_t)info2[2] && it2[1] == (int64_t)info2[6]
              && it2[0] > 0,
          "ProphetForecaster objective_ (%g, %g) / n_iter_ (%lld, %lld) are not info_'s columns 1 / 2", (double)obj2[0],
          (double)obj2[1], (long long)it2[0], (long long)it2[1]);
    OK(mojolearn_member_free(fb, sb));
    /* t as float32 days: the same bits (each day is exact in float32) */
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &fb, &sb));
    OK(pr_fit(fb, sb, t32, PR_N, MOJOLEARN_DTYPE_F32, y, 1, PR_N, hol, PR_N));
    pr_params(sb, p3, 4096, &r2, &c2);
    CHECK(c2 == c1 && memcmp(p1, p3, (size_t)c1 * sizeof(float)) == 0, "ProphetForecaster float32 t: params_ differ");
    OK(mojolearn_member_free(fb, sb));
#ifdef MOJOLEARN_DTYPE_DATETIME_NS
    /* t as datetime64[ns]: day k is k * 86400e9 ns, exact in float64 here, and ns / 86400e9 is k: the same bits */
    static int64_t ns[PR_N];
    for (int i = 0; i < PR_N; i++) ns[i] = (int64_t)(18000 + i) * 86400000000000LL;
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &fb, &sb));
    OK(pr_fit(fb, sb, ns, PR_N, MOJOLEARN_DTYPE_DATETIME_NS, y, 1, PR_N, hol, PR_N));
    pr_params(sb, p3, 4096, &r2, &c2);
    CHECK(c2 == c1 && memcmp(p1, p3, (size_t)c1 * sizeof(float)) == 0, "ProphetForecaster datetime t: params_ differ");
    OK(mojolearn_member_free(fb, sb));
#endif
#ifdef MOJOLEARN_VALUE_DATETIMES
    /* explicit changepoints as days (an ARRAY) and as datetime64[ns] (audit-p3-n-prophet SHARED NEED X3): the RUN's
     * same days, so the same params_ bits */
    {
        static float pd[4096], pn[4096];
        const char *ck[1] = {"changepoints"};
        const int64_t ak[1] = {MOJOLEARN_VALUE_ARRAY};
        const int64_t dk[1] = {MOJOLEARN_VALUE_DATETIMES};
        const double cnum[1] = {0.0};
        const int64_t ccount[1] = {2};
        const double cdays[2] = {18050.0, 18100.0};
        const int64_t cns[2] = {18050LL * 86400000000000LL, 18100LL * 86400000000000LL};
        const double *cd[1] = {cdays};
        const void *cn[1] = {cns};
        int64_t rd = 0, cd_cols = 0;
        OK(mojolearn_estimator_new_named("ProphetForecaster", 1, ck, ak, cnum, ccount, NULL, cd, &fb, &sb));
        OK(pr_fit(fb, sb, t, PR_N, MOJOLEARN_DTYPE_F64, y, 1, PR_N, hol, PR_N));
        pr_params(sb, pd, 4096, &rd, &cd_cols);
        OK(mojolearn_member_free(fb, sb));
        OK(mojolearn_estimator_new_named("ProphetForecaster", 1, ck, dk, cnum, ccount, NULL, (const double *const *)cn,
                                         &fb, &sb));
        OK(pr_fit(fb, sb, t, PR_N, MOJOLEARN_DTYPE_F64, y, 1, PR_N, hol, PR_N));
        pr_params(sb, pn, 4096, &r2, &c2);
        CHECK(c2 == cd_cols && memcmp(pd, pn, (size_t)c2 * sizeof(float)) == 0,
              "ProphetForecaster datetime changepoints: params_ differ from the same days");
        OK(mojolearn_member_free(fb, sb));
    }
#endif
    /* the RUN's refusals (xseq_prophet_run.mojo:87-125) */
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &fb, &sb));
    double swapped[PR_N];
    memcpy(swapped, t, sizeof swapped);
    swapped[3] = t[4];
    swapped[4] = t[3];
    REFUSED(pr_fit(fb, sb, swapped, PR_N, MOJOLEARN_DTYPE_F64, y, 1, PR_N, NULL, 0), "ProphetForecaster unsorted t");
    EXPECT_TEXT("ValueError: ProphetForecaster: t must be sorted ascending");
    REFUSED(pr_fit(fb, sb, t, PR_N - 1, MOJOLEARN_DTYPE_F64, y, 1, PR_N, NULL, 0), "ProphetForecaster len(t) != len(y)");
    EXPECT_TEXT("ValueError: ProphetForecaster: y and t lengths differ, or fewer than 2 points");
    OK(mojolearn_member_free(fb, sb));
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ a pure linear trend */

static void pr_linear_case(void) {
    double t[PR_L], tf[10];
    float y[PR_L], fc[10];
    for (int i = 0; i < PR_L; i++) {
        t[i] = i;
        y[i] = (float)(3.0 + 0.05 * i);
    }
    for (int i = 0; i < 10; i++) tf[i] = PR_L + i;
    int64_t family = -1, state = 0;
    OK(pr_new_no_seasons(&family, &state));
    OK(pr_fit(family, state, t, PR_L, MOJOLEARN_DTYPE_F64, y, 1, PR_L, NULL, 0));
    OK(pr_predict(family, state, tf, 10, NULL, 0, fc, 1));
    /* PR_TOL of max|y| (module note: the class's documented parity with prophet, 1e-3 of max|y|, plus an equal
     * margin for prophet's own MAP of data exactly in its model class) */
    double top = 3.0 + 0.05 * (PR_L - 1);
    for (int i = 0; i < 10; i++) {
        double want = 3.0 + 0.05 * tf[i];
        CHECK(fabs((double)fc[i] - want) <= PR_TOL * top, "ProphetForecaster linear trend at t=%g: %g, the line %g",
              tf[i], (double)fc[i], want);
    }
    int64_t items = -1;
    OK(mojolearn_estimator_attribute_items("ProphetForecaster", state, "seasonalities", &items));
    CHECK(items == 0, "ProphetForecaster.seasonalities with every seasonality off: %lld items", (long long)items);
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ weekly seasonality, add_seasonality */

static void pr_weekly_case(void) {
    double t[PR_W];
    float y[PR_W], fit[PR_W];
    for (int i = 0; i < PR_W; i++) {
        t[i] = i;
        y[i] = (float)(10.0 + sin(2.0 * PR_PI * i / 7.0) + 0.5 * cos(4.0 * PR_PI * i / 7.0));
    }
    int64_t family = -1, state = 0, r = 0, c = 0, dt = -1, items = -1;
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_estimator_attribute_items("ProphetForecaster", state, "seasonalities", &items));
    CHECK(items == 0, "ProphetForecaster.seasonalities before fit: %lld items", (long long)items);
    OK(pr_fit(family, state, t, PR_W, MOJOLEARN_DTYPE_F64, y, 1, PR_W, NULL, 0));
    OK(pr_predict(family, state, t, PR_W, NULL, 0, fit, 1));
    double worst = 0.0, top = 0.0;
    for (int i = 0; i < PR_W; i++) {
        worst = fmax(worst, fabs((double)fit[i] - (double)y[i]));
        top = fmax(top, fabs((double)y[i]));
    }
    CHECK(worst <= PR_TOL * top, "ProphetForecaster weekly cycle in sample: max |error| %g (bound %g)", worst,
          PR_TOL * top);
    /* seasonalities: Python's dict as its items, a name (TEXT) then its (period, fourier_order, prior_scale) */
    OK(mojolearn_estimator_attribute_items("ProphetForecaster", state, "seasonalities", &items));
    double rec[3] = {0, 0, 0};
    char name[32];
    CHECK(items == 2, "ProphetForecaster.seasonalities after a 70-day daily fit: %lld items (weekly's name, values)",
          (long long)items);
    memset(name, 0, sizeof name);
    OK(mojolearn_estimator_attribute_item("ProphetForecaster", state, "seasonalities", 0, name, (int64_t)sizeof name,
                                          -1, &r, &c, &dt));
    CHECK(dt == MOJOLEARN_DTYPE_TEXT && c == 7 && strcmp(name, "weekly") == 0,
          "ProphetForecaster.seasonalities item 0: '%s' (dtype %lld, %lld bytes), the name 'weekly'", name,
          (long long)dt, (long long)c);
    OK(mojolearn_estimator_attribute_item("ProphetForecaster", state, "seasonalities", 1, rec, (int64_t)sizeof rec, -1,
                                          &r, &c, &dt));
    CHECK(rec[0] == 7.0 && rec[1] == 3.0 && rec[2] == 10.0, "ProphetForecaster weekly record (%g, %g, %g)", rec[0],
          rec[1], rec[2]);
    /* a changed table after the fit: predict refuses it (xseq_prophet_run.mojo:204-209) */
    OK(pr_add(family, state, "weekly", 7.0, 4));
    REFUSED(pr_predict(family, state, t, PR_W, NULL, 0, fit, 1), "ProphetForecaster.predict after add_seasonality");
    EXPECT_TEXT("ValueError: ProphetForecaster seasonalities changed after fit; fit the model again");
    OK(mojolearn_member_free(family, state));
    /* add_seasonality before fit: the custom record comes first, params_ widens by 2 * order (5 + 3) */
    static float p[512];
    int64_t c0 = 0;
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(pr_fit(family, state, t, PR_W, MOJOLEARN_DTYPE_F64, y, 1, PR_W, NULL, 0));
    pr_params(state, p, 512, &r, &c0);
    OK(mojolearn_member_free(family, state));
    OK(pr_new(0, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(pr_add(family, state, "monthly", 30.5, 5));
    OK(pr_fit(family, state, t, PR_W, MOJOLEARN_DTYPE_F64, y, 1, PR_W, NULL, 0));
    pr_params(state, p, 512, &r, &c);
    CHECK(c == c0 + 10, "ProphetForecaster params_ with monthly order 5: %lld columns, %lld without", (long long)c,
          (long long)c0);
    OK(mojolearn_estimator_attribute_items("ProphetForecaster", state, "seasonalities", &items));
    CHECK(items == 4, "ProphetForecaster.seasonalities monthly + weekly: %lld items (two names, two records)",
          (long long)items);
    memset(name, 0, sizeof name);
    OK(mojolearn_estimator_attribute_item("ProphetForecaster", state, "seasonalities", 0, name, (int64_t)sizeof name,
                                          -1, &r, &c, &dt));
    CHECK(strcmp(name, "monthly") == 0, "ProphetForecaster.seasonalities first name '%s', add_seasonality's 'monthly'",
          name);
    OK(mojolearn_estimator_attribute_item("ProphetForecaster", state, "seasonalities", 1, rec, (int64_t)sizeof rec, -1,
                                          &r, &c, &dt));
    CHECK(rec[0] == 30.5 && rec[1] == 5.0 && rec[2] == 10.0, "ProphetForecaster monthly record (%g, %g, %g)", rec[0],
          rec[1], rec[2]);
    memset(name, 0, sizeof name);
    OK(mojolearn_estimator_attribute_item("ProphetForecaster", state, "seasonalities", 2, name, (int64_t)sizeof name,
                                          -1, &r, &c, &dt));
    CHECK(strcmp(name, "weekly") == 0, "ProphetForecaster.seasonalities second name '%s', the automatic 'weekly'", name);
    /* add_seasonality's refusals (prophet_lifecycle_pyapi_pack.mojo:100-105) */
    REFUSED(pr_add(family, state, "monthly", 30.5, 0), "ProphetForecaster.add_seasonality fourier_order 0");
    EXPECT_TEXT("ValueError: add_seasonality: period > 0 and fourier_order >= 1");
    REFUSED(pr_add(family, state, "monthly", -1.0, 3), "ProphetForecaster.add_seasonality period -1");
    EXPECT_TEXT("ValueError: add_seasonality: period > 0 and fourier_order >= 1");
    REFUSED(pr_add(family, state, NULL, 7.0, 3), "ProphetForecaster.add_seasonality name 1");
    EXPECT_TEXT("TypeError: seasonality name requires a native string");
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ construction refusals */

static void pr_construct_case(void) {
    int64_t family = -1, state = 0;
    const char *gk[1] = {"growth"};
    const int64_t text[1] = {MOJOLEARN_VALUE_TEXT};
    const double zero[1] = {0};
    const char *flat[1] = {"flat"};
    const char *logistic[1] = {"logistic"};
    REFUSED(pr_new(1, gk, text, zero, NULL, flat, &family, &state), "ProphetForecaster growth='flat'");
    EXPECT_TEXT("NotImplementedError: ProphetForecaster: requested growth is not implemented ('linear')");
    REFUSED(pr_new(1, gk, text, zero, NULL, logistic, &family, &state), "ProphetForecaster growth='logistic'");
    EXPECT_TEXT("NotImplementedError: ProphetForecaster: requested growth is not implemented ('linear')");
    const char *mk[1] = {"seasonality_mode"};
    const char *bad[1] = {"both"};
    REFUSED(pr_new(1, mk, text, zero, NULL, bad, &family, &state), "ProphetForecaster seasonality_mode='both'");
    EXPECT_TEXT("ValueError: seasonality_mode must be 'additive' or 'multiplicative'");
    const char *mult[1] = {"multiplicative"};
    OK(pr_new(1, mk, text, zero, NULL, mult, &family, &state));
    OK(mojolearn_member_free(family, state));
    /* weekly_seasonality=None: Python stores it (prophet_lifecycle_pyapi_pack.mojo:67-71) and int()s it at the fit only
     * when the table has no 'weekly' (xseq_prophet_native_door.mojo:126-134) */
    static double t[PR_W];
    static float y[PR_W];
    for (int i = 0; i < PR_W; i++) {
        t[i] = i;
        y[i] = (float)(10.0 + sin(2.0 * PR_PI * i / 7.0));
    }
    const char *wk[1] = {"weekly_seasonality"};
    const int64_t none[1] = {MOJOLEARN_VALUE_NONE};
    OK(pr_new(1, wk, none, zero, NULL, NULL, &family, &state));
    REFUSED(pr_fit(family, state, t, PR_W, MOJOLEARN_DTYPE_F64, y, 1, PR_W, NULL, 0),
            "ProphetForecaster weekly_seasonality=None at fit");
    EXPECT_TEXT("TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'");
    OK(pr_add(family, state, "weekly", 7.0, 2));
    OK(pr_fit(family, state, t, PR_W, MOJOLEARN_DTYPE_F64, y, 1, PR_W, NULL, 0));
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3prophet(void) {
    pr_construct_case();
    pr_structure_case();
    pr_linear_case();
    pr_weekly_case();
    printf("capi_smoke: p3prophet (ProphetForecaster, FORECAST_X kind 8) done\n");
}

#endif /* MOJOLEARN_SMOKE_P3PROPHET_H */
