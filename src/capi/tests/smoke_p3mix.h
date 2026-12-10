/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3mix.h: lane P3-M-MIX (C_LIBRARY_PASS3_SPEC.md 7.1, wave 1) through C. Included by capi/tests/capi_smoke.c
 * AFTER its macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as `smoke_p3mix();` from main.
 *
 * Lane csmoke2-b (2026-12-09) and lane conv-a (2026-12-09): every member check moved to member cases
 * (member_cases_csmoke_b.json p3mix_*; member_cases_conv_a.json p3mix_*: the two groups split, bic / aic from score by
 * scikit-learn's formulas, the vector starts, warm_start, the starts' refusals; C recoverable at 5962180d95). What
 * stays here (C interface): the rows x cols mojolearn_estimator_attribute reports for covariances_ /
 * precisions_cholesky_ / means_ by covariance type (audit-p3-m-mix: bindings/member_xcluster_public_door.mojo:1554-1557
 * `mixture_by_type_shape`: full k x d x d read as k x d*d, tied d x d, diag k x d, spherical k read as 1 x k).
 */
#ifndef MOJOLEARN_SMOKE_P3MIX_H
#define MOJOLEARN_SMOKE_P3MIX_H

#define P3MIX_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define P3MIX_COLS MOJOLEARN_CONFORMANCE_COLS

/* GaussianMixture(n_components=2, random_state, covariance_type=<type> [, warm_start=True]) or, type NULL, the
 * default route's GaussianMixture(n_components=2, random_state, max_iter=50), fitted on the fixture (twice when warm) */
static int64_t p3mix_fitted(const char *type, int64_t random_state, int warm, int64_t *family) {
    const char *k[4] = {"n_components", "random_state", type ? "covariance_type" : "max_iter", "warm_start"};
    int64_t kk[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, type ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_INT,
                     MOJOLEARN_VALUE_BOOL};
    double nn[4] = {0, 0, 0, 1};
    int64_t ii[4] = {2, random_state, type ? 0 : 50, 0};
    const char *tt[4] = {NULL, NULL, type, NULL};
    int64_t state = 0;
    OK(mojolearn_estimator_new_named("GaussianMixture", warm ? 4 : 3, k, kk, nn, ii, tt, NULL, family, &state));
    for (int f = 0; state && f < (warm ? 2 : 1); f++)
        OK(mojolearn_member_fit(*family, state, MOJOLEARN_CONFORMANCE_X, P3MIX_ROWS, P3MIX_COLS, MOJOLEARN_DTYPE_F32,
                                NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0,
                                NULL, NULL, NULL, NULL, NULL, NULL));
    return state;
}

/* the rows x cols the core reports for attribute `name` of the fitted state */
static void p3mix_shape(const char *what, int64_t state, const char *name, int64_t rows, int64_t cols) {
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute("GaussianMixture", state, name, NULL, 0, -1, &r, &c, &t));
    CHECK(r == rows && c == cols, "%s: %s is %lld x %lld, not %lld x %lld", what, name, (long long)r, (long long)c,
          (long long)rows, (long long)cols);
}

static void smoke_p3mix(void) {
    int64_t family = -1;
    /* full (the default route, n_components 2, random_state 7): k x d*d */
    int64_t state = p3mix_fitted(NULL, 7, 0, &family);
    if (state) {
        p3mix_shape("GaussianMixture (full)", state, "covariances_", 2, 9);
        p3mix_shape("GaussianMixture (full)", state, "precisions_cholesky_", 2, 9);
        OK(mojolearn_member_free(family, state));
    }
    /* diag (random_state 3): k x d */
    state = p3mix_fitted("diag", 3, 0, &family);
    if (state) {
        p3mix_shape("GaussianMixture (diag)", state, "covariances_", 2, 3);
        p3mix_shape("GaussianMixture (diag)", state, "precisions_cholesky_", 2, 3);
        OK(mojolearn_member_free(family, state));
    }
    /* spherical, warm_start=True, two fits (random_state 5): 1 x k */
    state = p3mix_fitted("spherical", 5, 1, &family);
    if (state) {
        p3mix_shape("GaussianMixture (spherical)", state, "covariances_", 1, 2);
        p3mix_shape("GaussianMixture (spherical)", state, "precisions_cholesky_", 1, 2);
        OK(mojolearn_member_free(family, state));
    }
    /* tied (random_state 1): d x d; means_ k x d */
    state = p3mix_fitted("tied", 1, 0, &family);
    if (state) {
        p3mix_shape("GaussianMixture (tied)", state, "covariances_", 3, 3);
        p3mix_shape("GaussianMixture (tied)", state, "precisions_cholesky_", 3, 3);
        p3mix_shape("GaussianMixture (tied)", state, "means_", 2, 3);
        OK(mojolearn_member_free(family, state));
    }
}

#endif /* MOJOLEARN_SMOKE_P3MIX_H */
