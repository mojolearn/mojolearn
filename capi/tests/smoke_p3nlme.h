/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3nlme.h: NonlinearMixedEffects (family NLME, 50) and pharmacometrics.read_nmtran through the C
 * library (lane N-NLME, pass 3, 2026-12-06; audit p3-n-nlme), included by capi_smoke.c after its helpers (OK / CHECK
 * / REFUSED / EXPECT_TEXT / last_error). Part "p3nlme".
 *
 * THE DECIDING TEST (C_LIBRARY_PASS3_SPEC.md 7.1 row N-NLME: "smoke_p3nlme against checks/oracle_fixtures/
 * pharmacometrics"): that directory holds no NLME or NM-TRAN fixture (expm.oracle, expm_multiply.oracle only), so
 * every expectation below comes from the Python behaviour's source, file:line beside each: the boundary tests
 * bindings/mojolearn/tests/test_nlme_boundary.py, test_nlme_gaps2_boundary.py and test_nmtran_boundary.py (their
 * design: 5 subjects, records at 0, 1, 2, 4, 8 h, 100 mg at 0 h, theta [2, 20], omega [0.09, 0.04], sigma [0.01],
 * max_iter 5), the door's refusal texts, the docstrings of bindings/mojolearn/_pmx_estimator.py, and for read_nmtran
 * the parser's rules (nlme/nmtran.mojo, file:line beside each derived value). Properties, never invented numbers:
 * shapes, NaN where Python writes NaN, the log-likelihood / AIC / BIC identities, a fixed THETA held exactly, the same
 * bits for the records in reverse order, seeds.
 *
 * THE C FORM (core/schema/nlme.json "source"; audit p3-n-nlme): Python's call. X = ID and TIME (float32 rows x 2),
 * y = DV; AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV are optional keyword ARRAYS of those names (here AMT, and RATE
 * for a record refusal). predict is op PREDICT (keywords kind, AMT ...); simulate op PREDICT with flags query 0 + 1
 * (keywords seed, n_replicates, AMT ...), its dst r x n. Needs lane P3-M-XDEC's G1 (array keywords on methods).
 */
#ifndef MOJOLEARN_SMOKE_P3NLME_H
#define MOJOLEARN_SMOKE_P3NLME_H

#include <math.h>
#include <string.h>
#include <stdlib.h>

enum { P3N_SUBJECTS = 5, P3N_TIMES = 5, P3N_N = 25, P3N_COLS = 2 };

static const char *P3N_EST = "NonlinearMixedEffects";
static float p3n_x[P3N_N * P3N_COLS];
static float p3n_rev[P3N_N * P3N_COLS];
static double p3n_amt[P3N_N];
static double p3n_amt_rev[P3N_N];

/* test_nlme_boundary.py:16-20 `_design`: ids 1..5 repeated, times 0 1 2 4 8; AMT 100 at time 0 (a keyword array) */
static void p3n_design(void) {
    static const float times[P3N_TIMES] = {0.0f, 1.0f, 2.0f, 4.0f, 8.0f};
    for (int s = 0; s < P3N_SUBJECTS; s++)
        for (int t = 0; t < P3N_TIMES; t++) {
            int r = s * P3N_TIMES + t;
            p3n_x[r * P3N_COLS] = (float)(s + 1);
            p3n_x[r * P3N_COLS + 1] = times[t];
            p3n_amt[r] = t == 0 ? 100.0 : 0.0;
        }
    for (int r = 0; r < P3N_N; r++) {
        memcpy(p3n_rev + r * P3N_COLS, p3n_x + (P3N_N - 1 - r) * P3N_COLS, sizeof(float) * P3N_COLS);
        p3n_amt_rev[r] = p3n_amt[P3N_N - 1 - r];
    }
}

/* test_nlme_boundary.py:23-26 `_model`: theta [2, 20], omega [0.09, 0.04], sigma [0.01], max_iter 5, plus one more
   named value (key2: TEXT, INT or BOOL; or NUMBERS of `n2` values at tuple2) */
static int64_t p3n_new_with(const char *key2, int64_t kind2, const char *text2, int64_t int2, const double *tuple2,
                            int64_t *state) {
    static const double theta[2] = {2.0, 20.0};
    static const double omega[2] = {0.09, 0.04};
    static const double sigma[1] = {0.01};
    const char *keys[5] = {"theta", "omega", "sigma", "max_iter", key2};
    int64_t kinds[5] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_INT,
                        kind2};
    double numbers[5] = {0, 0, 0, 5, (double)int2};
    int64_t integers[5] = {2, 2, 1, 5, int2};
    const char *texts[5] = {NULL, NULL, NULL, NULL, text2};
    const double *tuples[5] = {theta, omega, sigma, NULL, tuple2};
    int64_t family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(P3N_EST, key2 ? 5 : 4, keys, kinds, numbers, integers, texts, tuples, &family,
                                         state);
}

static int64_t p3n_new(const char *key2, int64_t kind2, const char *text2, int64_t int2, int64_t *state) {
    return p3n_new_with(key2, kind2, text2, int2, NULL, state);
}

/* fit(ID, TIME, DV, AMT=amt[, key2=values2]) (values2: P3N_N doubles) */
static int64_t p3n_fit_kw(int64_t state, const float *x, const float *dv, const double *amt, const char *key2,
                          const double *values2) {
    const char *keys[2] = {"AMT", key2};
    int64_t kinds[2] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS};
    double numbers[2] = {0.0, 0.0};
    int64_t integers[2] = {P3N_N, P3N_N};
    const double *tuples[2] = {amt, values2};
    return mojolearn_member_fit(MOJOLEARN_FAMILY_NLME, state, x, P3N_N, P3N_COLS, MOJOLEARN_DTYPE_F32, dv, P3N_N, 1,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, key2 ? 2 : 1, keys, kinds, numbers, integers, NULL, tuples);
}

static int64_t p3n_fit(int64_t state, const float *x, const float *dv, const double *amt) {
    return p3n_fit_kw(state, x, dv, amt, NULL, NULL);
}

/* simulate(ID, TIME, AMT=amt, seed=seed) into dst (P3N_N float32, one replicate) */
static int64_t p3n_simulate(int64_t state, const float *x, const double *amt, int64_t seed, float *dst) {
    const char *keys[2] = {"seed", "AMT"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NUMBERS};
    double numbers[2] = {(double)seed, 0.0};
    int64_t integers[2] = {seed, P3N_N};
    const double *tuples[2] = {NULL, amt};
    void *dsts[1] = {dst};
    int64_t ranks[1] = {2};
    int64_t shape[2] = {1, P3N_N};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    return mojolearn_member_call_named(MOJOLEARN_FAMILY_NLME, state, MOJOLEARN_OP_PREDICT, x, P3N_N, P3N_COLS,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       MOJOLEARN_DTYPE_F32, 2, keys, kinds, numbers, integers, NULL, tuples, NULL, 0,
                                       NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, 0 + 1, NULL, NULL);
}

/* predict(ID, TIME, AMT=amt, kind=kind) (kind NULL: the default 'ipred') into dst (P3N_N float32) */
static int64_t p3n_predict(int64_t state, const float *x, const double *amt, const char *kind, float *dst) {
    const char *keys[2] = {"AMT", "kind"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_TEXT};
    double numbers[2] = {0.0, 0.0};
    int64_t integers[2] = {P3N_N, 0};
    const char *texts[2] = {NULL, kind};
    const double *tuples[2] = {amt, NULL};
    void *dsts[1] = {dst};
    int64_t ranks[1] = {1};
    int64_t shape[1] = {P3N_N};
    const int64_t *shapes[1] = {shape};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t nk = kind ? 2 : 1;
    return mojolearn_member_call_named(MOJOLEARN_FAMILY_NLME, state, MOJOLEARN_OP_PREDICT, x, P3N_N, P3N_COLS,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                       MOJOLEARN_DTYPE_F32, nk, keys, kinds, numbers, integers, texts, tuples, NULL, 0,
                                       NULL, NULL, NULL, NULL, NULL, 1, dsts, ranks, shapes, dtypes, 0, NULL, NULL);
}

/* attribute `name` of the fitted state as float64 (cap values); its element count (-1 refused); *rows / *cols */
static int64_t p3n_attr(int64_t state, const char *name, double *dst, int64_t cap, int64_t *rows, int64_t *cols) {
    int64_t dtype = -1;
    *rows = -1;
    *cols = -1;
    if (mojolearn_estimator_attribute(P3N_EST, state, name, NULL, 0, -1, rows, cols, &dtype) != 0) return -1;
    int64_t n = *rows * *cols;
    if (n < 0 || n > cap) return -1;
    if (n > 0 && mojolearn_estimator_attribute(P3N_EST, state, name, dst, n * 8, MOJOLEARN_DTYPE_F64, rows, cols,
                                               &dtype) != 0)
        return -1;
    return n;
}

static double p3n_scalar(int64_t state, const char *name) {
    double v = NAN;
    int64_t r, c;
    return p3n_attr(state, name, &v, 1, &r, &c) == 1 ? v : NAN;
}

static void smoke_p3nlme_estimator(void) {
    p3n_design();
    int64_t m = 0;
    /* simulate before fit: an unfitted state simulates from the initial estimates (_pmx_estimator.py:470-471);
       test_nlme_boundary.py:41-43: NaN on the dose records (time 0), finite on the observations */
    OK(p3n_new(NULL, 0, NULL, 0, &m));
    float dv[P3N_N];
    OK(p3n_simulate(m, p3n_x, p3n_amt, 1, dv));
    int shapes_ok = 1;
    for (int r = 0; r < P3N_N; r++) {
        int dose = p3n_x[r * P3N_COLS + 1] == 0.0f;
        shapes_ok = shapes_ok && (dose ? isnan(dv[r]) : isfinite(dv[r]));
    }
    CHECK(shapes_ok, "simulate: DV must be NaN at time 0 and finite after (test_nlme_boundary.py:43)");
    /* fit returns; the attributes' shapes and types (test_nlme_boundary.py:44-61) */
    OK(p3n_fit(m, p3n_x, dv, p3n_amt));
    double buf[64];
    int64_t rows = 0, cols = 0;
    CHECK(p3n_attr(m, "theta_", buf, 64, &rows, &cols) == 2, "theta_ has 2 values (:45)");
    CHECK(p3n_attr(m, "omega_", buf, 64, &rows, &cols) == 4 && rows == 2 && cols == 2, "omega_ is 2 x 2 (:46)");
    CHECK(p3n_attr(m, "sigma_", buf, 64, &rows, &cols) == 1, "sigma_ has 1 value (:47)");
    CHECK(p3n_attr(m, "eta_", buf, 64, &rows, &cols) == 10 && rows == 5 && cols == 2, "eta_ is 5 x 2 (:48)");
    CHECK(p3n_attr(m, "subject_ids_", buf, 64, &rows, &cols) == 5 && buf[0] == 1.0 && buf[4] == 5.0,
          "subject_ids_ are 1 .. 5 (:49)");
    static const char *per_record[4] = {"pred_", "ipred_", "iwres_", "cwres_"};
    for (int k = 0; k < 4; k++)
        CHECK(p3n_attr(m, per_record[k], buf, 64, &rows, &cols) == P3N_N, "%s has one value per record (:50-51)",
              per_record[k]);
    p3n_attr(m, "cwres_", buf, 64, &rows, &cols);
    CHECK(isnan(buf[0]) && isnan(buf[5]), "cwres_ is NaN on the dose records (:52)");
    CHECK(p3n_scalar(m, "n_subjects_") == 5.0 && p3n_scalar(m, "n_observations_") == 20.0,
          "n_subjects_ 5, n_observations_ 20 (:53-54)");
    double ofv = p3n_scalar(m, "ofv_");
    double m2ll = ofv + 20.0 * log(2.0 * 3.141592653589793);
    CHECK(fabs(p3n_scalar(m, "loglik_") - (-0.5 * m2ll)) <= 1e-9, "loglik_ = -(ofv_ + N log 2 pi) / 2 (:58)");
    CHECK(fabs(p3n_scalar(m, "aic_") - (m2ll + 2.0 * 5.0)) <= 1e-9, "aic_ with p = 5 (:59)");
    CHECK(fabs(p3n_scalar(m, "bic_") - (m2ll + 5.0 * log(20.0))) <= 1e-9, "bic_ with p = 5 (:60)");
    CHECK(p3n_attr(m, "covariance_", buf, 64, &rows, &cols) == 25 && rows == 5, "covariance_ is 5 x 5 (:61)");
    float pred[P3N_N];
    OK(p3n_predict(m, p3n_x, p3n_amt, NULL, pred));
    /* the records in reverse order: the same estimates, bit for bit; per-record outputs in the caller's order
       (test_nlme_boundary.py:65-74) */
    double theta_a[2], theta_b[2];
    int64_t r2 = 0;
    OK(p3n_new(NULL, 0, NULL, 0, &r2));
    float dv_rev[P3N_N];
    for (int r = 0; r < P3N_N; r++) dv_rev[r] = dv[P3N_N - 1 - r];
    OK(p3n_fit(r2, p3n_rev, dv_rev, p3n_amt_rev));
    p3n_attr(m, "theta_", theta_a, 2, &rows, &cols);
    p3n_attr(r2, "theta_", theta_b, 2, &rows, &cols);
    CHECK(memcmp(theta_a, theta_b, sizeof theta_a) == 0, "theta_ of the reversed records differs (:72)");
    /* the digest of two equal fits is one digest (core/member_digest.mojo, lane M-DIGEST: the core's one rule) */
    {
        int64_t s3 = 0, len_a = 0, len_b = 0;
        char da[80], db[80];
        OK(p3n_new(NULL, 0, NULL, 0, &s3));
        OK(p3n_fit(s3, p3n_x, dv, p3n_amt));
        OK(mojolearn_member_digest(MOJOLEARN_FAMILY_NLME, m, da, (int64_t)sizeof da, &len_a));
        OK(mojolearn_member_digest(MOJOLEARN_FAMILY_NLME, s3, db, (int64_t)sizeof db, &len_b));
        CHECK(len_a == 64 && len_b == 64 && strcmp(da, db) == 0, "two equal fits give two digests: %s / %s", da, db);
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, s3));
    }
    /* simulate's seed (test_nlme_boundary.py:77-81) */
    float a[P3N_N], b[P3N_N], c[P3N_N];
    OK(p3n_simulate(m, p3n_x, p3n_amt, 4, a));
    OK(p3n_simulate(m, p3n_x, p3n_amt, 4, b));
    OK(p3n_simulate(m, p3n_x, p3n_amt, 5, c));
    int same_ab = 1, same_ac = 1;
    for (int r = 0; r < P3N_N; r++) {
        if (!(a[r] == b[r] || (isnan(a[r]) && isnan(b[r])))) same_ab = 0;
        if (!(a[r] == c[r] || (isnan(a[r]) && isnan(c[r])))) same_ac = 0;
    }
    CHECK(same_ab && !same_ac, "simulate: seed 4 twice equal, seed 5 differs (:81)");
    /* kind (test_nlme_boundary.py:127-131; the door's words, bindings/nlme_native_door.mojo:779) and a subject the fit
       did not see: its IPRED is its PRED */
    REFUSED(p3n_predict(m, p3n_x, p3n_amt, "cwres", pred), "kind='cwres'");
    EXPECT_TEXT("ValueError: kind must be 'ipred' or 'pred', not 'cwres'");
    float x_new[P3N_N * P3N_COLS];
    memcpy(x_new, p3n_x, sizeof x_new);
    for (int r = 0; r < P3N_N; r++) x_new[r * P3N_COLS] = 99.0f;
    float ip[P3N_N], pp[P3N_N];
    OK(p3n_predict(m, x_new, p3n_amt, "ipred", ip));
    OK(p3n_predict(m, x_new, p3n_amt, "pred", pp));
    CHECK(memcmp(ip, pp, sizeof ip) == 0, "a new subject's IPRED is its PRED (:131)");
    /* a SAEM attribute of a FOCEI fit: Python has none (bindings/nlme_saem_unpack.mojo sets it only for SAEM) */
    int64_t attr_dtype = -1;
    CHECK(mojolearn_estimator_attribute(P3N_EST, m, "loglik_is_", buf, 8, -1, &rows, &cols, &attr_dtype) != 0,
          "loglik_is_ of a focei fit must be refused");
    EXPECT_TEXT("AttributeError: 'NonlinearMixedEffects' object has no attribute 'loglik_is_'");
    /* the record arrays' refusals in the door's words (bindings/nlme_native_door.mojo:494-503 `_column`): an AMT of
       24 values for 25 records; X of 3 columns (the C form's own words) */
    REFUSED(mojolearn_member_fit(MOJOLEARN_FAMILY_NLME, m, p3n_x, P3N_N, P3N_COLS, MOJOLEARN_DTYPE_F32, dv, P3N_N, 1,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F32, 1, (const char *const[]){"AMT"},
                                 (const int64_t[]){MOJOLEARN_VALUE_NUMBERS}, (const double[]){0.0},
                                 (const int64_t[]){P3N_N - 1}, NULL, (const double *const[]){p3n_amt}),
            "AMT of 24 values");
    EXPECT_TEXT("ValueError: AMT has 24 values; ID has 25");
    {
        float x3[P3N_N * 3];
        memset(x3, 0, sizeof x3);
        REFUSED(mojolearn_member_fit(MOJOLEARN_FAMILY_NLME, m, x3, P3N_N, 3, MOJOLEARN_DTYPE_F32, dv, P3N_N, 1,
                                     MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0,
                                     MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "X of 3 columns");
        EXPECT_TEXT("ValueError: mojolearn core C API: NonlinearMixedEffects takes X as the records' ID and TIME "
                    "columns (rows x 2; AMT, EVID, MDV, RATE, CMT, SS, II, ADDL and COV are keyword arrays, as "
                    "Python's fit, predict and simulate take them), got 3 columns");
    }
    double unused = 0.0;
    REFUSED(mojolearn_member_call(MOJOLEARN_FAMILY_NLME, m, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                  NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, &unused, 1, 1,
                                  MOJOLEARN_DTYPE_F64, 1 + 1, NULL),
            "to_nmtran (c_pending)");
    CHECK(strstr(last_error(), "to_nmtran writes the control stream") != NULL, "to_nmtran's c_pending words: %s",
          last_error());
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, r2));
    /* PROPERTIES OF A FIT, checkable without a reference number (audit p3-n-nlme):
       (a) a fixed THETA keeps its initial value exactly and has no standard error (_pmx_estimator.py:252-256;
           test_nlme_gaps2_boundary.py:40-42: theta_[1] == 20.0 at rel 1e-12, theta_se_[1] NaN); here both fixed:
           theta_ is [2.0, 20.0] bit for bit (the fixed value is written back, never estimated) and both SEs NaN
       (b) covariance=False: no covariance step, every standard error NaN (_pmx_estimator.py:301-302 "NaN when the
           covariance step fails or is off"; test_nlme_boundary.py:162-163: correlation_ all NaN, covariance_message_
           '') */
    {
        static const double both[2] = {1.0, 1.0};
        int64_t s = 0;
        OK(p3n_new_with("theta_fixed", MOJOLEARN_VALUE_NUMBERS, NULL, 2, both, &s));
        OK(p3n_fit(s, p3n_x, dv, p3n_amt));
        double th[2] = {0, 0}, se[2] = {0, 0};
        CHECK(p3n_attr(s, "theta_", th, 2, &rows, &cols) == 2 && th[0] == 2.0 && th[1] == 20.0,
              "theta_fixed=[True, True]: theta_ must be [2.0, 20.0] exactly, got [%.17g, %.17g]", th[0], th[1]);
        CHECK(p3n_attr(s, "theta_se_", se, 2, &rows, &cols) == 2 && isnan(se[0]) && isnan(se[1]),
              "theta_fixed=[True, True]: theta_se_ must be NaN");
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, s));
        OK(p3n_new("covariance", MOJOLEARN_VALUE_BOOL, NULL, 0, &s));
        OK(p3n_fit(s, p3n_x, dv, p3n_amt));
        int all_nan = p3n_attr(s, "theta_se_", se, 2, &rows, &cols) == 2 && isnan(se[0]) && isnan(se[1]);
        all_nan = all_nan && p3n_attr(s, "correlation_", buf, 64, &rows, &cols) == 25;
        for (int k = 0; k < 25 && all_nan; k++) all_nan = isnan(buf[k]);
        CHECK(all_nan, "covariance=False: theta_se_ and correlation_ must be NaN (test_nlme_boundary.py:163)");
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, s));
    }
    /* predict before fit: NotFittedError (test_nlme_boundary.py:123-124; bindings/nlme_native_door.mojo:765) */
    OK(p3n_new(NULL, 0, NULL, 0, &m));
    REFUSED(p3n_predict(m, p3n_x, p3n_amt, NULL, pred), "predict before fit");
    EXPECT_TEXT("NotFittedError: This NonlinearMixedEffects instance is not fitted yet. Call 'fit' first.");
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
    /* the constructor values: refused at fit, never at construction, in the door's words (test_nlme_boundary.py:
       84-102; bindings/nlme_native_door.mojo:244, :267, :336; nlme/settings.mojo:129) */
    struct { const char *key; int64_t kind; const char *text; const char *want; } bad[4] = {
        {"method", MOJOLEARN_VALUE_TEXT, "imp",
         "ValueError: method must be 'fo', 'foce', 'focei', 'laplace' or 'saem', not 'imp'"},
        {"eta", MOJOLEARN_VALUE_TEXT, "KA",
         "ValueError: eta names KA, which is not a parameter of this model (CL, V)"},
        {"covariates", MOJOLEARN_VALUE_TEXT, "CL\x1f" "0\x1f" "logistic\x1f" "70.0\x1f" "0.75",
         "ValueError: a covariate's kind must be 'power', 'exponential' or 'linear', not 'logistic'"},
        {"theta", MOJOLEARN_VALUE_NONE, NULL, "ValueError: theta (initial estimates) is required"},
    };
    for (int k = 0; k < 4; k++) {
        int64_t s = 0;
        if (bad[k].kind == MOJOLEARN_VALUE_NONE) {
            /* theta=None given by name after the shared values: the later value would be a repeated name, so this
               case names theta alone with omega and sigma */
            static const double omega[2] = {0.09, 0.04};
            static const double sigma[1] = {0.01};
            const char *keys[3] = {"theta", "omega", "sigma"};
            int64_t kinds[3] = {MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_NUMBERS};
            double numbers[3] = {0, 0, 0};
            int64_t integers[3] = {0, 2, 1};
            const double *tuples[3] = {NULL, omega, sigma};
            int64_t family = -1;
            OK(mojolearn_estimator_new_named(P3N_EST, 3, keys, kinds, numbers, integers, NULL, tuples, &family, &s));
        } else {
            OK(p3n_new(bad[k].key, bad[k].kind, bad[k].text, 0, &s));
        }
        REFUSED(p3n_fit(s, p3n_x, dv, p3n_amt), bad[k].key);
        EXPECT_TEXT(bad[k].want);
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, s));
    }
    /* a record refusal (test_nlme_boundary.py:108-110; nlme/records.mojo:84-85): RATE -1 on a dose, given as the
       keyword array RATE, as Python's fit takes it */
    double rate[P3N_N];
    memset(rate, 0, sizeof rate);
    rate[0] = -1.0; /* record 0 (ID 1, time 0, the dose) */
    OK(p3n_new(NULL, 0, NULL, 0, &m));
    REFUSED(p3n_fit_kw(m, p3n_x, dv, p3n_amt, "RATE", rate), "RATE -1");
    const char *modelled = "ValueError: modelled infusion rates and durations (RATE -1, -2) are not supported";
    CHECK(strncmp(last_error(), modelled, strlen(modelled)) == 0, "RATE -1 refusal: %s", last_error());
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
}

/* read_nmtran's specification text for `text` (NULL when refused); the caller frees it */
static char *p3n_read_nmtran(int64_t function, const char *text) {
    const char *keys[1] = {"control_stream"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    double numbers[1] = {0.0};
    int64_t integers[1] = {0};
    const char *tx[1] = {text};
    int64_t result = 0;
    if (mojolearn_function_call(function, 1, keys, kinds, numbers, integers, tx, NULL, NULL, 0, NULL, NULL, NULL,
                                NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, &result) != 0)
        return NULL;
    int64_t rows = -1, cols = -1, dtype = -1;
    char *spec = NULL;
    if (mojolearn_result_get(result, "value", NULL, 0, -1, &rows, &cols, &dtype) == 0) {
        int64_t n = rows * (cols > 0 ? cols : 1);
        CHECK(dtype == MOJOLEARN_DTYPE_U8 && n > 0, "read_nmtran spec: dtype %lld, %lld bytes", (long long)dtype,
              (long long)n);
        spec = (char *)calloc((size_t)(n > 0 ? n : 0) + 1, 1);
        if (spec && n > 0 && mojolearn_result_get(result, "value", spec, n, -1, &rows, &cols, &dtype) != 0) {
            free(spec);
            spec = NULL;
        }
    }
    mojolearn_result_free(result);
    return spec;
}

/* pharmacometrics.read_nmtran (the function): substrings of json.dumps of Python's dict (the C output's contract,
   json.dumps defaults: ", " and ": ", insertion order, repr(float), true / false / null, -Infinity / Infinity).
   The values come from (1) the docstring examples of bindings/mojolearn/_pmx_estimator.py (:650-668 read_nmtran,
   :536-553 from_nmtran), (2) test_nmtran_boundary.py's STREAM and its assertions (:13-31, :47-58, :86-91), and
   (3) derivations by the parser's rules, each cited: the combined error's sigma order (additive, proportional:
   nlme/nmtran.mojo:3060-3063, so Y = F + F*EPS(1) + EPS(2) with $SIGMA 0.01 0.1 gives [0.1, 0.01]); a THETA without
   bounds is (-inf, inf) in theta_lower / theta_upper (bindings/nlme_nmtran_door.mojo:230-231); every non-dropped
   $INPUT column has its 0-based position (:196-199); a natural lower bound 0 is no estimator bound and an unset flag
   list is None (test_nmtran_boundary.py:90); ETAs all present map to 0, 1, ... (nlme/nmtran.mojo:2996). */
static void smoke_p3nlme_nmtran(void) {
    static const char *oral = "$PROBLEM oral\n$INPUT ID TIME AMT DV WT\n$DATA theo.csv\n$SUBROUTINES ADVAN2 TRANS2\n"
                              "$PK\n  TVCL = THETA(2)*(WT/70)**THETA(4)\n  KA = THETA(1)*EXP(ETA(1))\n"
                              "  CL = TVCL*EXP(ETA(2))\n  V = THETA(3)*EXP(ETA(3))\n  S2 = V\n$ERROR\n"
                              "  Y = F + F*EPS(1) + EPS(2)\n$THETA (0, 1.5) (0, 0.04) (0, 0.5) 0.75\n"
                              "$OMEGA 0.5 0.1 0.1\n$SIGMA 0.01 0.1\n$ESTIMATION METHOD=1 INTER\n";
    static const char *one = "$PROBLEM one compartment\n$INPUT ID TIME AMT DV\n$DATA data.csv IGNORE=@\n"
                             "$SUBROUTINES ADVAN1 TRANS2\n$PK\n  CL = THETA(1)*EXP(ETA(1))\n  V = THETA(2)*EXP(ETA(2))\n"
                             "  S1 = V\n$ERROR\n  Y = F*(1+EPS(1))\n$THETA (0, 2) (0, 20)\n$OMEGA 0.09 0.04\n"
                             "$SIGMA 0.01\n$ESTIMATION METHOD=1 INTERACTION\n";
    static const char *stream = "$PROBLEM boundary\n$INPUT ID TIME AMT EVID DV WT\n$DATA data.csv IGNORE=@\n"
                                "$SUBROUTINES ADVAN1 TRANS2\n$PK\n  TVCL = THETA(1)*(WT/70)**THETA(3)\n"
                                "  CL = TVCL*EXP(ETA(1))\n  V = THETA(2)*EXP(ETA(2))\n  S1 = V\n$ERROR\n"
                                "  Y = F*(1+EPS(1))\n$THETA (0, 2) (0, 20) 0.75\n$OMEGA 0.09 0.04\n$SIGMA 0.01\n"
                                "$ESTIMATION METHOD=1 INTERACTION MAXEVAL=3\n$COVARIANCE\n";
    static const char *fixed = "$PROBLEM boundary\n$INPUT ID TIME AMT EVID DV WT\n$DATA data.csv IGNORE=@\n"
                               "$SUBROUTINES ADVAN1 TRANS2\n$PK\n  TVCL = THETA(1)*(WT/70)**THETA(3)\n"
                               "  CL = TVCL*EXP(ETA(1))\n  V = THETA(2)*EXP(ETA(2))\n  S1 = V\n$ERROR\n"
                               "  Y = F*(1+EPS(1))\n$THETA (0, 2) (1, 20, 50) 0.75 FIX\n$OMEGA 0.09 0.04\n$SIGMA 0.01\n"
                               "$ESTIMATION METHOD=1 INTERACTION MAXEVAL=3\n$COVARIANCE\n";
    enum { P3N_STREAMS = 4, P3N_WANT = 7 };
    const char *texts[P3N_STREAMS] = {oral, one, stream, fixed};
    const char *want[P3N_STREAMS][P3N_WANT] = {
        {"\"covariates\": [[\"CL\", 0, \"power\", 70.0, 0.75]]",
         "\"advan\": 2, \"trans\": 2, \"model\": \"one_compartment_oral\"",
         "\"estimator\": {\"model\": \"one_compartment_oral\", \"parameterization\": \"clearance\", "
         "\"method\": \"focei\", \"theta\": [1.5, 0.04, 0.5], \"omega\": [0.5, 0.1, 0.1], \"sigma\": [0.1, 0.01], "
         "\"eta\": [\"KA\", \"CL\", \"V\"], \"eta_model\": [\"exponential\", \"exponential\", \"exponential\"], "
         "\"error\": \"combined\"",
         "\"columns\": {\"ID\": 0, \"TIME\": 1, \"AMT\": 2, \"DV\": 3, \"WT\": 4}",
         "\"theta_lower\": [0.0, 0.0, 0.0, -Infinity], \"theta_upper\": [Infinity, Infinity, Infinity, Infinity], "
         "\"theta_fix\": [false, false, false, false]",
         "\"eta_index\": [0, 1, 2]", NULL},
        {"\"method\": \"focei\"", "\"theta\": [2.0, 20.0]",
         "\"covariates\": null, \"theta_bounds\": null, \"theta_fixed\": null", NULL, NULL, NULL, NULL},
        {"\"estimator\": {\"model\": \"one_compartment\", \"parameterization\": \"clearance\", \"method\": \"focei\", "
         "\"theta\": [2.0, 20.0], \"omega\": [0.09, 0.04], \"sigma\": [0.01], \"eta\": [\"CL\", \"V\"], "
         "\"eta_model\": [\"exponential\", \"exponential\"], \"error\": \"proportional\", "
         "\"covariates\": [[\"CL\", 0, \"power\", 70.0, 0.75]], \"theta_bounds\": null, \"theta_fixed\": null",
         "\"covariance\": true, \"covariance_matrix\": \"sandwich\", \"max_iter\": 3}",
         "\"columns\": {\"ID\": 0, \"TIME\": 1, \"AMT\": 2, \"EVID\": 3, \"DV\": 4, \"WT\": 5}",
         "\"cov_columns\": [[\"WT\", \"WT\", null]]",
         "\"data\": {\"file\": \"data.csv\", ",
         "\"ignore\": \"@\"",
         "\"theta_lower\": [0.0, 0.0, -Infinity], \"theta_upper\": [Infinity, Infinity, Infinity]"},
        {"\"theta_bounds\": [null, [1.0, 50.0]]", "\"covariate_fixed\": [true]", NULL, NULL, NULL, NULL, NULL},
    };
    int64_t function = -1;
    OK(mojolearn_function_find("pharmacometrics.read_nmtran", &function));
    for (int k = 0; k < P3N_STREAMS; k++) {
        char *spec = p3n_read_nmtran(function, texts[k]);
        CHECK(spec != NULL, "read_nmtran of stream %d refused: %s", k, last_error());
        for (int w = 0; spec && w < P3N_WANT && want[k][w]; w++)
            CHECK(strstr(spec, want[k][w]) != NULL, "read_nmtran stream %d: %s not in the specification", k,
                  want[k][w]);
        free(spec);
    }
}

static void smoke_p3nlme(void) {
    smoke_p3nlme_estimator();
    smoke_p3nlme_nmtran();
}

#endif /* MOJOLEARN_SMOKE_P3NLME_H */
