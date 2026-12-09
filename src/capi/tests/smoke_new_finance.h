/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_new_finance.h: THE COVARIANCE FAMILY THROUGH C (lane new-finance, 2026-12-06). Included by
 * capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as
 * `smoke_new_finance();` from main (WIRING LINES of ~/mojolearn-evidence/briefs-20261206/new-finance-RESULT.md).
 *
 * EmpiricalCovariance, ShrunkCovariance, LedoitWolf and OAS constructed BY NAME with non-default parameters, fitted on
 * data B (16 x 2: the rows (2,0), (-2,0), (0,1), (0,-1) four times; mean 0, empirical covariance C = diag(2, 0.5)),
 * then every method (score, mahalanobis, error_norm, get_precision) and every attribute, two fits' digests equal,
 * and one refusal with its exact text. EXPECTATIONS ARE CLOSED FORMS of scikit-learn's formulas (the derivations are
 * those of capi/tests/function_conformance_new_finance.json):
 *   LedoitWolf: shrinkage_ 17/72, covariance_ diag(131.25/72, 48.75/72);
 *   OAS: shrinkage_ 28/51, covariance_ diag(81/51, 46.5/51);
 *   ShrunkCovariance(shrinkage=0.5): covariance_ 0.5 C + 0.625 I = diag(1.625, 0.875);
 *   EmpiricalCovariance(assume_centered=True): covariance_ C, location_ 0;
 *   mahalanobis of (2, 0) under a diagonal covariance diag(a, b): 4 / a; of (0, 1): 1 / b;
 *   score = (-mean distance + log det(precision) - 2 log(2 pi)) / 2 with the mean distance (8 * 4 / a + 8 / b) / 16;
 *   error_norm(covariance_) = 0; get_precision() = diag(1 / a, 1 / b).
 */
#ifndef MOJOLEARN_SMOKE_NEW_FINANCE_H
#define MOJOLEARN_SMOKE_NEW_FINANCE_H

#define NF_ROWS 16
#define NF_COLS 2

static const float NF_X[NF_ROWS * NF_COLS] = {
    2, 0, -2, 0, 0, 1, 0, -1, 2, 0, -2, 0, 0, 1, 0, -1,
    2, 0, -2, 0, 0, 1, 0, -1, 2, 0, -2, 0, 0, 1, 0, -1};

static int nf_close(double got, double want, double tol) {
    return fabs(got - want) <= tol * (1.0 + fabs(want));
}

/* one estimator: construct by name (one parameter), fit, every method and attribute against the closed forms
 * a = covariance_[0, 0], b = covariance_[1, 1] (the off-diagonal is 0) and the shrinkage `lam` (< 0: no shrinkage_) */
static void nf_case(const char *est, const char *key, int64_t kind, double number, double a, double b, double lam) {
    int64_t family = -1, state = 0, state2 = 0;
    const char *keys[1] = {key};
    int64_t kinds[1] = {kind};
    double numbers[1] = {number};
    int64_t integers[1] = {(int64_t)number};
    OK(mojolearn_estimator_new_named(est, 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, NF_X, NF_ROWS, NF_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                            MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    float cov[4] = {-7, -7, -7, -7};
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute(est, state, "covariance_", cov, sizeof cov, MOJOLEARN_DTYPE_F32, &rows, &cols,
                                     &dtype));
    CHECK(rows == 2 && cols == 2, "%s covariance_ shape %lld x %lld", est, (long long)rows, (long long)cols);
    CHECK(nf_close(cov[0], a, 1e-5) && fabs(cov[1]) <= 1e-6 && fabs(cov[2]) <= 1e-6 && nf_close(cov[3], b, 1e-5),
          "%s covariance_ [%g %g %g %g], want diag(%g, %g)", est, cov[0], cov[1], cov[2], cov[3], a, b);
    float loc[2] = {-7, -7};
    OK(mojolearn_estimator_attribute(est, state, "location_", loc, sizeof loc, MOJOLEARN_DTYPE_F32, &rows, &cols,
                                     &dtype));
    CHECK(fabs(loc[0]) <= 1e-6 && fabs(loc[1]) <= 1e-6, "%s location_ [%g %g], want 0", est, loc[0], loc[1]);
    if (lam >= 0) {
        double shrink = -7;
        OK(mojolearn_estimator_attribute(est, state, "shrinkage_", &shrink, sizeof shrink, MOJOLEARN_DTYPE_F64, &rows,
                                         &cols, &dtype));
        CHECK(nf_close(shrink, lam, 1e-5), "%s shrinkage_ %g, want %g", est, shrink, lam);
    }
    /* mahalanobis (SCORE_SAMPLES): rows (2,0) and (0,1) */
    float dist[NF_ROWS];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, NF_X, NF_ROWS, NF_COLS, MOJOLEARN_DTYPE_F32,
                             NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, dist, NF_ROWS, 1,
                             MOJOLEARN_DTYPE_F32, 0, NULL));
    CHECK(nf_close(dist[0], 4.0 / a, 1e-5) && nf_close(dist[2], 1.0 / b, 1e-5),
          "%s mahalanobis [%g .. %g], want %g and %g", est, dist[0], dist[2], 4.0 / a, 1.0 / b);
    /* score: the Gaussian log-likelihood of the training rows */
    double value = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, NF_X, NF_ROWS, NF_COLS, MOJOLEARN_DTYPE_F32, NULL, 0,
                             0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0,
                             &value));
    double mean_dist = (8.0 * 4.0 / a + 8.0 * 1.0 / b) / 16.0;
    double want = 0.5 * (-mean_dist - log(a * b) - 2.0 * 1.8378770664093453);
    CHECK(nf_close(value, want, 1e-5), "%s score %g, want %g", est, value, want);
    /* error_norm(covariance_) = 0 (query 1 + 1 in the flags' query field) */
    value = NAN;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, cov, 2, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 1 + 1,
                             &value));
    CHECK(fabs(value) <= 1e-6, "%s error_norm(covariance_) %g, want 0", est, value);
    /* get_precision (PREDICT, query 2): no X */
    float prec[4] = {-7, -7, -7, -7};
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                             MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, prec, 2, 2, MOJOLEARN_DTYPE_F32, 2 + 1,
                             NULL));
    CHECK(nf_close(prec[0], 1.0 / a, 1e-5) && nf_close(prec[3], 1.0 / b, 1e-5),
          "%s get_precision diag (%g, %g), want (%g, %g)", est, prec[0], prec[3], 1.0 / a, 1.0 / b);
    /* the digest of two fits on the same data is one digest (identical library) */
    OK(mojolearn_estimator_new_named(est, 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state2));
    OK(mojolearn_member_fit(family, state2, NF_X, NF_ROWS, NF_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                            MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    char d1[128] = "", d2[128] = "";
    int64_t l1 = 0, l2 = 0;
    if (mojolearn_member_digest(family, state, d1, sizeof d1, &l1) == 0
            && mojolearn_member_digest(family, state2, d2, sizeof d2, &l2) == 0) {
        CHECK(strcmp(d1, d2) == 0, "%s two fits, two digests: %s / %s", est, d1, d2);
        printf("capi_smoke: new_finance %s digest %s\n", est, d1);
    } else {
        printf("capi_smoke: new_finance %s digest refused: %s\n", est, last_error());
    }
    OK(mojolearn_member_free(family, state2));
    OK(mojolearn_member_free(family, state));
}

static void smoke_new_finance(void) {
    nf_case("LedoitWolf", "block_size", MOJOLEARN_VALUE_INT, 7, 131.25 / 72.0, 48.75 / 72.0, 17.0 / 72.0);
    nf_case("OAS", "store_precision", MOJOLEARN_VALUE_BOOL, 0, 81.0 / 51.0, 46.5 / 51.0, 28.0 / 51.0);
    nf_case("ShrunkCovariance", "shrinkage", MOJOLEARN_VALUE_FLOAT, 0.5, 1.625, 0.875, -1.0);
    nf_case("EmpiricalCovariance", "assume_centered", MOJOLEARN_VALUE_BOOL, 1, 2.0, 0.5, -1.0);
    /* OAS(store_precision=False): precision_ is None (an empty block), get_precision still answers */
    {
        int64_t family = -1, state = 0;
        const char *keys[1] = {"store_precision"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
        double numbers[1] = {0};
        int64_t integers[1] = {0};
        OK(mojolearn_estimator_new_named("OAS", 1, keys, kinds, numbers, integers, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, NF_X, NF_ROWS, NF_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL,
                                NULL, NULL, NULL, NULL, NULL));
        int64_t rows = -1, cols = -1, dtype = -1;
        int64_t rc = mojolearn_estimator_attribute("OAS", state, "precision_", NULL, 0, MOJOLEARN_DTYPE_F32, &rows,
                                                   &cols, &dtype);
        printf("capi_smoke: new_finance OAS(store_precision=False) precision_: rc %lld, %lld x %lld (%s)\n",
               (long long)rc, (long long)rows, (long long)cols, rc ? last_error() : "an empty block: None");
        CHECK(rc != 0 || rows * cols == 0, "OAS(store_precision=False) precision_ holds %lld words",
              (long long)(rows * cols));
        OK(mojolearn_member_free(family, state));
    }
    /* one refusal, scikit-learn's words (sklearn ShrunkCovariance._parameter_constraints: Interval(Real, 0, 1,
     * closed='both')); checked at fit, as scikit-learn's `_fit_context` checks it */
    {
        int64_t family = -1, state = 0;
        const char *keys[1] = {"shrinkage"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {2.0};
        int64_t rc = mojolearn_estimator_new_named("ShrunkCovariance", 1, keys, kinds, numbers, NULL, NULL, NULL,
                                                   &family, &state);
        if (rc == 0) {
            REFUSED(mojolearn_member_fit(family, state, NF_X, NF_ROWS, NF_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                         MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0,
                                         NULL, NULL, NULL, NULL, NULL, NULL),
                    "ShrunkCovariance(shrinkage=2.0)");
            OK(mojolearn_member_free(family, state));
        }
        EXPECT_TEXT("ValueError: The 'shrinkage' parameter of ShrunkCovariance must be a float in the range [0.0, "
                    "1.0]. Got 2.0 instead.");
    }
}

#endif /* MOJOLEARN_SMOKE_NEW_FINANCE_H */
