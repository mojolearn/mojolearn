/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_new_finance.h: THE COVARIANCE FAMILY THROUGH C (lane new-finance, 2026-12-06). Included by
 * capi/tests/capi_smoke.c AFTER its macros (CHECK, OK, last_error) and called as `smoke_new_finance();` from main.
 *
 * Lane csmoke2-a (2026-12-09): the closed forms of EmpiricalCovariance, ShrunkCovariance, LedoitWolf and OAS on data B
 * (covariance_, location_, shrinkage_, mahalanobis, score, error_norm, get_precision) and ShrunkCovariance's
 * shrinkage=2.0 refusal moved to member_cases_csmoke_a.json (new_finance_*; C recoverable at 830ccb6d3b). What stays,
 * WAITING on a member case form (FORM NEEDED: an outcome that may be served or refused): two fits' digests equal when
 * both are answered; OAS(store_precision=False).precision_ refused or an empty block (None).
 */
#ifndef MOJOLEARN_SMOKE_NEW_FINANCE_H
#define MOJOLEARN_SMOKE_NEW_FINANCE_H

#define NF_ROWS 16
#define NF_COLS 2

static const float NF_X[NF_ROWS * NF_COLS] = {
    2, 0, -2, 0, 0, 1, 0, -1, 2, 0, -2, 0, 0, 1, 0, -1,
    2, 0, -2, 0, 0, 1, 0, -1, 2, 0, -2, 0, 0, 1, 0, -1};

/* a state of `est` (one parameter) fitted on data B */
static int64_t nf_fitted(const char *est, const char *key, int64_t kind, double number, int64_t *family) {
    int64_t state = 0;
    const char *keys[1] = {key};
    int64_t kinds[1] = {kind};
    double numbers[1] = {number};
    int64_t integers[1] = {(int64_t)number};
    OK(mojolearn_estimator_new_named(est, 1, keys, kinds, numbers, integers, NULL, NULL, family, &state));
    OK(mojolearn_member_fit(*family, state, NF_X, NF_ROWS, NF_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                            MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
    return state;
}

/* the digest of two fits on the same data is one digest, when the library answers it */
static void nf_case(const char *est, const char *key, int64_t kind, double number) {
    int64_t family = -1;
    int64_t state = nf_fitted(est, key, kind, number, &family);
    int64_t state2 = nf_fitted(est, key, kind, number, &family);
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
    nf_case("LedoitWolf", "block_size", MOJOLEARN_VALUE_INT, 7);
    nf_case("OAS", "store_precision", MOJOLEARN_VALUE_BOOL, 0);
    nf_case("ShrunkCovariance", "shrinkage", MOJOLEARN_VALUE_FLOAT, 0.5);
    nf_case("EmpiricalCovariance", "assume_centered", MOJOLEARN_VALUE_BOOL, 1);
    /* OAS(store_precision=False): precision_ is None (an empty block) or refused */
    {
        int64_t family = -1;
        int64_t state = nf_fitted("OAS", "store_precision", MOJOLEARN_VALUE_BOOL, 0, &family);
        int64_t rows = -1, cols = -1, dtype = -1;
        int64_t rc = mojolearn_estimator_attribute("OAS", state, "precision_", NULL, 0, MOJOLEARN_DTYPE_F32, &rows,
                                                   &cols, &dtype);
        printf("capi_smoke: new_finance OAS(store_precision=False) precision_: rc %lld, %lld x %lld (%s)\n",
               (long long)rc, (long long)rows, (long long)cols, rc ? last_error() : "an empty block: None");
        CHECK(rc != 0 || rows * cols == 0, "OAS(store_precision=False) precision_ holds %lld words",
              (long long)(rows * cols));
        OK(mojolearn_member_free(family, state));
    }
}

#endif /* MOJOLEARN_SMOKE_NEW_FINANCE_H */
