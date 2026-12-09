/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3autoarima.h: AUTOARIMA FROM PLAIN C (lane P3-N-AUTOARIMA, 2026-12-06; FORECAST_X kind 7: the member
 * tsa/autoarima_member.mojo over the body tsa/auto_arima_search.mojo; its schema entry is in the lane's RESULT,
 * ~/mojolearn-evidence/briefs-20261206/p3-n-autoarima-RESULT.md "WIRING LINES"). Included by capi/tests/capi_smoke.c
 * just before main() (it uses that file's CHECK, OK, REFUSED, EXPECT_TEXT and last_error) and called after
 * column_conformance_case():
 *
 *     #include "smoke_p3autoarima.h"    (before int main)
 *     smoke_p3autoarima();              (after column_conformance_case(); in main)
 *
 * The series are built here from integers (every product exact, so no contraction can change a value; the generator
 * tools/ops/gen_autoarima_parity_fixture.py builds the same float32 words). Expectations are properties of the
 * Python behaviour (file:line beside each) or the Python path's own result on the same series and column, stored once
 * by the orchestrator in smoke_p3autoarima_fixture.h (RUN OWED: the generator above; without it the parity part
 * prints that it is owed and the property parts still run). No number is invented:
 *
 *   ONE CANDIDATE   search(d=0, p=1, q=0, fit_intercept=True) leaves the single order (1, 0, 0, 0, 0, 0, 0, 1) for
 *                   every series (the door's grid: bindings/autoarima_search_pyapi_door.mojo:300-317; s, P, Q clipped
 *                   to 0 without a season: :169-172), one model of every series, and fit() is that ARIMA fitted on
 *                   the whole batch with fit's maxiter 1000 (bindings/tsa_autoarima_native_door.mojo:120-138): so its
 *                   forecast(3) is ARIMA(order=(1, 0, 0)) (trend None: an intercept with d = 0, maxiter 1000) fitted
 *                   by the C library on the same series, BIT FOR BIT. predict(60, 63) is the same values
 *                   (bindings/mojolearn/_arima_impl.py:617, the ARIMA member's span form).
 *   GRID            search(d=[0, 1], p=[1, 2], q=[0, 1]): d_ in {0, 1}; order_ row i is (p, d_[i], q, 0, 0, 0, 0, k)
 *                   with p in {1, 2}, q in {0, 1}, k in {0, 1} (:300-317); every row is one of `models`, the models
 *                   are distinct and in trial order; ic_ finite; a second state given the same calls gives the same
 *                   order_, ic_ and forecast bits (one body, no randomness); with the fixture, d_, order_, ic_ and
 *                   forecast(3) equal the Python path's bits.
 *   REFUSALS        the doors' words: fit before search (tsa_autoarima_native_door.mojo:74), d_ before search (a
 *                   plain attribute), models before search is Python's [] (_x_sequence_autoarima.py: set at
 *                   construction, autoarima_lifecycle_pyapi_door.mojo:153), predict before fit (the public door's
 *                   NotFittedError, tsa_public_native_door.mojo:361-363), forecast before fit
 *                   (autoarima_lifecycle_pyapi_door.mojo:188), forecast() without nsteps (Python's argument
 *                   TypeError), ic (autoarima_search_pyapi_door.mojo:150), no valid p (:135), several D with a
 *                   season (:166), a d list not 0 .. d_max (:217), fit(method="css") (tsa_autoarima_native_door.mojo
 *                   :84), level (autoarima_lifecycle_pyapi_door.mojo:177), and a search after a fit drops the fitted
 *                   models ("call fit() first", the door's commit of `_fitted` = [None, ...], :517).
 *
 *   PROBES          (audit-p3-n-autoarima) D of any kind without a season is accepted (the door reads D only with
 *                   one, :163-164); D / d / fit_intercept of a kind the door's `_options` refuses and h=nan are
 *                   refused; with the fixture, in Python's own words (the generator records them).
 *
 * search is the PARTIAL_FIT operation (MOJOLEARN_OP_PARTIAL_FIT), fit the FIT, predict the plain PREDICT and forecast
 * the PREDICT query 1 (flags 2), all X-less; endog is the constructor's ARRAY, lent by the core at every fit.
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3AUTOARIMA_H
#define MOJOLEARN_SMOKE_P3AUTOARIMA_H

#if defined(__has_include)
#if __has_include("smoke_p3autoarima_fixture.h")
#include "smoke_p3autoarima_fixture.h"
#endif
#endif

enum { AA_S = 4, AA_T = 60, AA_W = 8, AA_H = 3 };

/* the series (row-major AA_S x AA_T): an AR(1)-like recurrence on integer shocks, the last series with a linear
 * trend; every product is by a power of two (exact), one rounding per add, then one float32 rounding (RNE) */
static void aa_series(double *wide, float *y) {
    for (int b = 0; b < AA_S; b++) {
        double x = 0.0;
        for (int t = 0; t < AA_T; t++) {
            long e = ((long)t * 7919L + (long)b * 104729L + 13L) % 97L - 48L;
            x = (t == 0) ? (double)e * 0.0625 : x * 0.5 + (double)e * 0.0625;
            double v = (b == AA_S - 1) ? x + (double)t * 0.25 : x;
            y[b * AA_T + t] = (float)v;
            wide[b * AA_T + t] = (double)y[b * AA_T + t];
        }
    }
}

/* AutoARIMA(endog) by name: endog an ARRAY of AA_S x AA_T doubles (the float32 words widened: exact) */
static int64_t aa_new(const double *wide, int64_t *family, int64_t *state) {
    const char *k[1] = {"endog"};
    int64_t kk[1] = {MOJOLEARN_VALUE_ARRAY};
    double nn[1] = {(double)AA_T};
    int64_t ii[1] = {AA_S * AA_T};
    const double *uu[1] = {wide};
    return mojolearn_estimator_new_named("AutoARIMA", 1, k, kk, nn, ii, NULL, uu, family, state);
}

/* search(...) (PARTIAL_FIT) and fit(...) (FIT) with `n` keywords */
static int64_t aa_stage(int64_t family, int64_t state, int64_t flags, int64_t n, const char *const *keys,
                        const int64_t *kinds, const double *numbers, const int64_t *integers, const char *const *texts,
                        const double *const *tuples) {
    return mojolearn_member_fit(family, state, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, flags, 0, NULL, 0, 0, 0, n, keys, kinds, numbers, integers,
                                texts, tuples);
}

/* predict (query1 0) / forecast (query1 2: query 1 + 1) through mojolearn_member_call_named, dst rows x cols */
static int64_t aa_call(int64_t family, int64_t state, int64_t query1, int64_t n, const char *const *keys,
                       const int64_t *kinds, const double *numbers, const int64_t *integers, const char *const *texts,
                       float *dst, int64_t rows, int64_t cols) {
    void *dsts[1] = {dst};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {rows, cols};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t result = -1;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       0, NULL, 0, MOJOLEARN_DTYPE_F32, n, keys, kinds, numbers, integers, texts, NULL,
                                       NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, query1, NULL,
                                       &result);
}

static int64_t aa_forecast(int64_t family, int64_t state, int64_t steps, float *dst) {
    const char *k[1] = {"nsteps"};
    const int64_t kk[1] = {MOJOLEARN_VALUE_INT};
    double n[1] = {(double)steps};
    int64_t i[1] = {steps};
    return aa_call(family, state, 2, 1, k, kk, n, i, NULL, dst, AA_S, steps);
}

/* the search of the GRID part: d=[0, 1], p=[1, 2], q=[0, 1] (number tuples) */
static int64_t aa_search_grid(int64_t family, int64_t state) {
    static const double d[2] = {0, 1}, p[2] = {1, 2}, q[2] = {0, 1};
    const char *k[3] = {"d", "p", "q"};
    const int64_t kk[3] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS};
    double nn[3] = {0, 0, 0};
    int64_t ii[3] = {2, 2, 2};
    const double *uu[3] = {d, p, q};
    return aa_stage(family, state, MOJOLEARN_OP_PARTIAL_FIT, 3, k, kk, nn, ii, NULL, uu);
}

/* one int64 attribute block rows x cols into dst */
static void aa_i64(int64_t state, const char *name, int64_t *dst, int64_t rows, int64_t cols) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("AutoARIMA", state, name, dst, rows * cols * (int64_t)sizeof(int64_t), -1, &r, &c,
                                     &t));
    CHECK(r * c == rows * cols && t == MOJOLEARN_DTYPE_I64, "AutoARIMA.%s: %lld x %lld dtype %lld", name, (long long)r,
          (long long)c, (long long)t);
}

static void aa_f64(int64_t state, const char *name, double *dst, int64_t n) {
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute("AutoARIMA", state, name, dst, n * (int64_t)sizeof(double), -1, &r, &c, &t));
    CHECK(r * c == n && t == MOJOLEARN_DTYPE_F64, "AutoARIMA.%s: %lld x %lld dtype %lld", name, (long long)r,
          (long long)c, (long long)t);
}

static int aa_finite(const float *v, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* ------------------------------------------------------------------ refusals before a search */

static void aa_refusal_case(const double *wide) {
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(aa_new(wide, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_FORECAST_X, "AutoARIMA family %lld", (long long)family);
    REFUSED(aa_stage(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "AutoARIMA.fit() before search");
    EXPECT_TEXT("RuntimeError: AutoARIMA: call search() before fit()");
    REFUSED(mojolearn_estimator_attribute("AutoARIMA", state, "d_", NULL, 0, -1, &r, &c, &t), "AutoARIMA.d_ before search");
    EXPECT_TEXT("AttributeError: 'AutoARIMA' object has no attribute 'd_'");
    OK(mojolearn_estimator_attribute("AutoARIMA", state, "models", NULL, 0, -1, &r, &c, &t));
    CHECK(r == 0, "AutoARIMA.models before search has %lld rows (Python's [])", (long long)r);
    float fc[AA_S * AA_H];
    REFUSED(aa_call(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, fc, AA_S, AA_H), "AutoARIMA.predict() before fit");
    EXPECT_TEXT("NotFittedError: This AutoARIMA instance is not fitted yet. Call 'fit' with appropriate arguments before "
                "using predict.");
    REFUSED(aa_forecast(family, state, AA_H, fc), "AutoARIMA.forecast(3) before fit");
    EXPECT_TEXT("RuntimeError: AutoARIMA: call fit() first");
    REFUSED(aa_call(family, state, 2, 0, NULL, NULL, NULL, NULL, NULL, fc, AA_S, AA_H), "AutoARIMA.forecast()");
    EXPECT_TEXT("TypeError: AutoARIMA.forecast() missing 1 required positional argument: 'nsteps'");
    {
        const char *k[1] = {"ic"};
        const int64_t kk[1] = {MOJOLEARN_VALUE_TEXT};
        double n[1] = {0};
        const char *tx[1] = {"hqic"};
        REFUSED(aa_stage(family, state, MOJOLEARN_OP_PARTIAL_FIT, 1, k, kk, n, NULL, tx, NULL), "search(ic='hqic')");
        EXPECT_TEXT("ValueError: AutoARIMA: ic must be aic, aicc or bic");
    }
    {
        static const double p[2] = {7, 8};
        const char *k[1] = {"p"};
        const int64_t kk[1] = {MOJOLEARN_VALUE_NUMBERS};
        double n[1] = {0};
        int64_t i[1] = {2};
        const double *u[1] = {p};
        REFUSED(aa_stage(family, state, MOJOLEARN_OP_PARTIAL_FIT, 1, k, kk, n, i, NULL, u), "search(p=[7, 8])");
        EXPECT_TEXT("ValueError: AutoARIMA: no valid option for p");
    }
    {
        static const double dd[2] = {0, 1};
        const char *k[2] = {"s", "D"};
        const int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NUMBERS};
        double n[2] = {4, 0};
        int64_t i[2] = {4, 2};
        const double *u[2] = {NULL, dd};
        REFUSED(aa_stage(family, state, MOJOLEARN_OP_PARTIAL_FIT, 2, k, kk, n, i, NULL, u), "search(s=4, D=[0, 1])");
        EXPECT_TEXT("NotImplementedError: AutoARIMA: seasonal_test over multiple D options is not implemented; pass D as "
                    "one value");
    }
    {
        static const double d[2] = {1, 2};
        const char *k[1] = {"d"};
        const int64_t kk[1] = {MOJOLEARN_VALUE_NUMBERS};
        double n[1] = {0};
        int64_t i[1] = {2};
        const double *u[1] = {d};
        REFUSED(aa_stage(family, state, MOJOLEARN_OP_PARTIAL_FIT, 1, k, kk, n, i, NULL, u), "search(d=[1, 2])");
        EXPECT_TEXT("NotImplementedError: AutoARIMA: a d option list must be 0, 1, ..., d_max");
    }
    /* the refused searches committed nothing: fit still says search first */
    REFUSED(aa_stage(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL), "AutoARIMA.fit() after refused searches");
    EXPECT_TEXT("RuntimeError: AutoARIMA: call search() before fit()");
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ the option-kind probes (audit-p3-n-autoarima) */

/* search(d=0, p=1, q=0, <extra>): `extra` one keyword of `kind` (its text or number); `s4` adds s=4 */
static int64_t aa_probe(int64_t family, int64_t state, const char *key, int64_t kind, const char *text, double number,
                        int s4, int with_d) {
    const char *k[5];
    int64_t kk[5];
    double nn[5];
    int64_t ii[5];
    const char *tx[5];
    int64_t n = 0;
    k[n] = "p"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 1; ii[n] = 1; tx[n] = NULL; n++;
    k[n] = "q"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 0; ii[n] = 0; tx[n] = NULL; n++;
    if (with_d) { k[n] = "d"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 0; ii[n] = 0; tx[n] = NULL; n++; }
    if (s4) { k[n] = "s"; kk[n] = MOJOLEARN_VALUE_INT; nn[n] = 4; ii[n] = 4; tx[n] = NULL; n++; }
    k[n] = key; kk[n] = kind; nn[n] = number; ii[n] = (int64_t)number; tx[n] = text; n++;
    return aa_stage(family, state, MOJOLEARN_OP_PARTIAL_FIT, n, k, kk, nn, ii, tx, NULL);
}

/* one probe: Python's words from the fixture when it exists (`want`, "" accepted), else the property stated */
static void aa_probe_expect(int64_t rc, const char *what, const char *want, int refused_without_fixture) {
    if (want != NULL) {
        if (want[0] == '\0') {
            CHECK(rc == 0, "%s: Python accepts it, the C library refused: %s", what, last_error());
        } else {
            CHECK(rc != 0, "%s: Python refuses it (%s), the C library accepted it", what, want);
            if (rc != 0) EXPECT_TEXT(want);
        }
        return;
    }
    if (refused_without_fixture) {
        CHECK(rc != 0, "%s was not refused", what);
    } else {
        CHECK(rc == 0, "%s was refused: %s", what, last_error());
    }
}

#ifdef P3AA_FIX_PROBES
#define AA_WANT(name) P3AA_FIX_TEXT_##name
#else
#define AA_WANT(name) NULL
#endif

static void aa_probe_case(const double *wide) {
    int64_t family = -1, state = 0;
    OK(aa_new(wide, &family, &state));
    /* D is read only with a season (bindings/autoarima_search_pyapi_door.mojo:163-164): any D is accepted without */
    aa_probe_expect(aa_probe(family, state, "D", MOJOLEARN_VALUE_TEXT, "x", 0, 0, 1), "search(D='x') without s",
                    AA_WANT(D_STR_NO_SEASON), 0);
    aa_probe_expect(aa_probe(family, state, "D", MOJOLEARN_VALUE_NONE, NULL, 0, 1, 1), "search(s=4, D=None)",
                    AA_WANT(D_NONE_SEASON), 1);
    aa_probe_expect(aa_probe(family, state, "D", MOJOLEARN_VALUE_FLOAT, NULL, 1.0, 1, 1), "search(s=4, D=1.0)",
                    AA_WANT(D_FLOAT_SEASON), 1);
    aa_probe_expect(aa_probe(family, state, "d", MOJOLEARN_VALUE_NONE, NULL, 0, 0, 0), "search(d=None)",
                    AA_WANT(D_NONE), 1);
    aa_probe_expect(aa_probe(family, state, "d", MOJOLEARN_VALUE_TEXT, "1", 0, 0, 0), "search(d='1')",
                    AA_WANT(D_TEXT), 1);
    aa_probe_expect(aa_probe(family, state, "d", MOJOLEARN_VALUE_FLOAT, NULL, 1.5, 0, 0), "search(d=1.5)",
                    AA_WANT(D_FLOAT), 1);
    aa_probe_expect(aa_probe(family, state, "fit_intercept", MOJOLEARN_VALUE_NONE, NULL, 0, 0, 1),
                    "search(fit_intercept=None)", AA_WANT(K_NONE), 1);
    aa_probe_expect(aa_probe(family, state, "fit_intercept", MOJOLEARN_VALUE_TEXT, "no", 0, 0, 1),
                    "search(fit_intercept='no')", AA_WANT(K_TEXT), 1);
    /* h: `_number(h) != 1e-8` refuses a NaN (autoarima_search_pyapi_door.mojo:156) */
    aa_probe_expect(aa_probe(family, state, "h", MOJOLEARN_VALUE_FLOAT, NULL, NAN, 0, 1), "search(h=nan)",
                    AA_WANT(H_NAN), 1);
#ifndef P3AA_FIX_PROBES
    printf("capi_smoke: AutoARIMA option-kind probe words are RUN OWED (tools/ops/gen_autoarima_parity_fixture.py "
           "--write)\n");
#endif
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ one candidate = ARIMA(1, 0, 0) */

static void aa_one_candidate_case(const float *y, const double *wide) {
    int64_t family = -1, state = 0;
    OK(aa_new(wide, &family, &state));
    {
        const char *k[4] = {"d", "p", "q", "fit_intercept"};
        const int64_t kk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL};
        double n[4] = {0, 1, 0, 1};
        int64_t i[4] = {0, 1, 0, 1};
        OK(aa_stage(family, state, MOJOLEARN_OP_PARTIAL_FIT, 4, k, kk, n, i, NULL, NULL));
    }
    int64_t order[AA_S * AA_W], models[AA_W], d[AA_S];
    aa_i64(state, "order_", order, AA_S, AA_W);
    aa_i64(state, "d_", d, AA_S, 1);
    aa_i64(state, "models", models, 1, AA_W);
    static const int64_t want[AA_W] = {1, 0, 0, 0, 0, 0, 0, 1};
    for (int s = 0; s < AA_S; s++) {
        CHECK(d[s] == 0, "AutoARIMA d_[%d] = %lld with d=0", s, (long long)d[s]);
        CHECK(memcmp(order + s * AA_W, want, sizeof want) == 0, "AutoARIMA order_[%d] is not (1, 0, 0, 0, 0, 0, 0, 1)", s);
    }
    CHECK(memcmp(models, want, sizeof want) == 0, "AutoARIMA models is not the one order");
    float fc[AA_S * AA_H];
    REFUSED(aa_forecast(family, state, AA_H, fc), "AutoARIMA.forecast(3) after search, before fit");
    EXPECT_TEXT("RuntimeError: AutoARIMA: call fit() first");
    {
        const char *k[1] = {"method"};
        const int64_t kk[1] = {MOJOLEARN_VALUE_TEXT};
        double n[1] = {0};
        const char *tx[1] = {"css"};
        REFUSED(aa_stage(family, state, 0, 1, k, kk, n, NULL, tx, NULL), "fit(method='css')");
        EXPECT_TEXT("NotImplementedError: AutoARIMA.fit: method ml with the default h only");
    }
    OK(aa_stage(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    for (int i = 0; i < AA_S * AA_H; i++) fc[i] = NAN;
    OK(aa_forecast(family, state, AA_H, fc));
    CHECK(aa_finite(fc, AA_S * AA_H), "AutoARIMA.forecast(3) is not finite");
    /* predict(60, 63): the same values (the ARIMA member's span predict, _arima_impl.py:617) */
    float span[AA_S * AA_H];
    {
        const char *k[2] = {"start", "end"};
        const int64_t kk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double n[2] = {AA_T, AA_T + AA_H};
        int64_t i[2] = {AA_T, AA_T + AA_H};
        OK(aa_call(family, state, 0, 2, k, kk, n, i, NULL, span, AA_S, AA_H));
        CHECK(memcmp(fc, span, sizeof fc) == 0, "AutoARIMA.forecast(3) differs from predict(60, 63)");
    }
    {
        const char *k[1] = {"level"};
        const int64_t kk[1] = {MOJOLEARN_VALUE_FLOAT};
        double n[1] = {0.95};
        REFUSED(aa_call(family, state, 0, 1, k, kk, n, NULL, NULL, span, AA_S, AA_H), "predict(level=0.95)");
        EXPECT_TEXT("NotImplementedError: AutoARIMA: prediction intervals (level) are not implemented");
    }
    /* the same model through the ARIMA estimator of the C library: ARIMA(order=(1, 0, 0)) fitted series-major on the
     * same series (trend None: an intercept with d = 0; maxiter 1000, fit's default) */
    int64_t arima_family = -1, arima = 0;
    OK(mojolearn_estimator_new_named("ARIMA", 0, NULL, NULL, NULL, NULL, NULL, NULL, &arima_family, &arima));
    OK(mojolearn_member_fit(arima_family, arima, NULL, 0, 0, MOJOLEARN_DTYPE_F32, y, AA_S, AA_T, MOJOLEARN_DTYPE_F32,
                            NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float direct[AA_S * AA_H];
    {
        const char *k[1] = {"steps"};
        const int64_t kk[1] = {MOJOLEARN_VALUE_INT};
        double n[1] = {AA_H};
        int64_t i[1] = {AA_H};
        void *dsts[1] = {direct};
        int64_t ranks[1] = {2};
        int64_t shape[2] = {AA_S, AA_H};
        const int64_t *shapes[1] = {shape};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
        int64_t result = -1;
        OK(mojolearn_member_call_named(arima_family, arima, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                       0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32, 1, k, kk, n, i, NULL, NULL, NULL, 0, NULL,
                                       NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, 1, NULL, &result));
    }
    CHECK(memcmp(fc, direct, sizeof fc) == 0,
          "AutoARIMA with the one order (1, 0, 0, k=1) forecasts other bits than ARIMA(order=(1, 0, 0)) on the same series");
    /* a new search drops the fitted models (the door's `_fitted` = [None, ...]) */
    OK(aa_search_grid(family, state));
    REFUSED(aa_forecast(family, state, AA_H, fc), "AutoARIMA.forecast(3) after a new search");
    EXPECT_TEXT("RuntimeError: AutoARIMA: call fit() first");
    OK(mojolearn_member_free(arima_family, arima));
    OK(mojolearn_member_free(family, state));
}

/* ------------------------------------------------------------------ the grid */

static void aa_grid_run(const double *wide, int64_t *order, int64_t *d, double *ic, float *fc, int64_t *n_models,
                        int64_t *models) {
    int64_t family = -1, state = 0, r = 0, c = 0, t = -1;
    OK(aa_new(wide, &family, &state));
    OK(aa_search_grid(family, state));
    aa_i64(state, "order_", order, AA_S, AA_W);
    aa_i64(state, "d_", d, AA_S, 1);
    aa_f64(state, "ic_", ic, AA_S);
    OK(mojolearn_estimator_attribute("AutoARIMA", state, "models", NULL, 0, -1, &r, &c, &t));
    CHECK(r >= 1 && r <= AA_S && c == AA_W && t == MOJOLEARN_DTYPE_I64, "AutoARIMA.models %lld x %lld dtype %lld",
          (long long)r, (long long)c, (long long)t);
    *n_models = r;
    if (r >= 1 && r <= AA_S) aa_i64(state, "models", models, r, AA_W);
    OK(aa_stage(family, state, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    OK(aa_forecast(family, state, AA_H, fc));
    OK(mojolearn_member_free(family, state));
}

static void aa_grid_case(const double *wide) {
    int64_t order[AA_S * AA_W], d[AA_S], models[AA_S * AA_W], n_models = 0;
    int64_t order2[AA_S * AA_W], d2[AA_S], models2[AA_S * AA_W], n_models2 = 0;
    double ic[AA_S], ic2[AA_S];
    float fc[AA_S * AA_H], fc2[AA_S * AA_H];
    aa_grid_run(wide, order, d, ic, fc, &n_models, models);
    for (int s = 0; s < AA_S; s++) {
        const int64_t *o = order + s * AA_W;
        CHECK(d[s] == 0 || d[s] == 1, "AutoARIMA d_[%d] = %lld outside d=[0, 1]", s, (long long)d[s]);
        CHECK(o[1] == d[s], "AutoARIMA order_[%d] d %lld differs from d_ %lld", s, (long long)o[1], (long long)d[s]);
        CHECK(o[0] >= 1 && o[0] <= 2 && o[2] >= 0 && o[2] <= 1 && o[3] == 0 && o[4] == 0 && o[5] == 0 && o[6] == 0 &&
                  (o[7] == 0 || o[7] == 1),
              "AutoARIMA order_[%d] = (%lld, %lld, %lld, %lld, %lld, %lld, %lld, %lld) outside the grid", s,
              (long long)o[0], (long long)o[1], (long long)o[2], (long long)o[3], (long long)o[4], (long long)o[5],
              (long long)o[6], (long long)o[7]);
        CHECK(isfinite(ic[s]), "AutoARIMA ic_[%d] is not finite", s);
        int found = 0;
        for (int64_t m = 0; m < n_models; m++)
            if (memcmp(models + m * AA_W, o, AA_W * sizeof(int64_t)) == 0) found++;
        CHECK(found == 1, "AutoARIMA order_[%d] is %d of the models (want exactly one)", s, found);
    }
    for (int64_t a = 0; a < n_models; a++)
        for (int64_t b = a + 1; b < n_models; b++)
            CHECK(memcmp(models + a * AA_W, models + b * AA_W, AA_W * sizeof(int64_t)) != 0,
                  "AutoARIMA models %lld and %lld repeat", (long long)a, (long long)b);
    CHECK(aa_finite(fc, AA_S * AA_H), "AutoARIMA grid forecast(3) is not finite");
    /* one body, no randomness: a second state given the same calls gives the same bits */
    aa_grid_run(wide, order2, d2, ic2, fc2, &n_models2, models2);
    CHECK(memcmp(order, order2, sizeof order) == 0 && memcmp(d, d2, sizeof d) == 0 && memcmp(ic, ic2, sizeof ic) == 0 &&
              memcmp(fc, fc2, sizeof fc) == 0 && n_models == n_models2,
          "two AutoARIMA states given the same search and fit differ");
#ifdef P3AA_FIXTURE
    /* the Python path's bits on this column (tools/ops/gen_autoarima_parity_fixture.py, stored once) */
    CHECK(memcmp(d, P3AA_FIX_D, sizeof d) == 0, "AutoARIMA d_ differs from the Python path's");
    CHECK(memcmp(order, P3AA_FIX_ORDER, sizeof order) == 0, "AutoARIMA order_ differs from the Python path's");
    CHECK(memcmp(ic, P3AA_FIX_IC_BITS, sizeof ic) == 0, "AutoARIMA ic_ differs from the Python path's (bits)");
    CHECK(memcmp(fc, P3AA_FIX_FORECAST_BITS, sizeof fc) == 0, "AutoARIMA forecast(3) differs from the Python path's");
#else
    printf("capi_smoke: AutoARIMA parity with the Python path is RUN OWED (tools/ops/gen_autoarima_parity_fixture.py "
           "--write: capi/tests/smoke_p3autoarima_fixture.h)\n");
#endif
}

static void smoke_p3autoarima(void) {
    static float y[AA_S * AA_T];
    static double wide[AA_S * AA_T];
    aa_series(wide, y);
    aa_refusal_case(wide);
    aa_probe_case(wide);
    aa_one_candidate_case(y, wide);
    aa_grid_case(wide);
}

#endif /* MOJOLEARN_SMOKE_P3AUTOARIMA_H */
