/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3gp.h: THE GAUSSIAN PROCESSES' PYTHON-ONLY SURFACE FROM PLAIN C (lane M-GP, pass 3 wave 1, 2026-12-06;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-GP). Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK,
 * REFUSED, EXPECT_TEXT, last_error) and conformance.h, run from main() as smoke_p3gp() (part "p3gp"). Every state is
 * made BY NAME on MOJOLEARN_DEVICE_DEFAULT and fitted on the "shared" conformance fixture (the class_y codes for the
 * classifier). Expectations are properties or the Python source's words (file:line beside each), never stored
 * numbers.
 *
 * Lane csmoke2-b (2026-12-09) and lane conv-a (2026-12-09): every member check moved to member cases
 * (member_cases_csmoke_b.json p3gp_*; member_cases_conv_a.json p3gp_*: the kernel by handle predicting as kernel=None,
 * RBF(2.0) predicting otherwise, a pair's theta / bounds, Sum commuting, optimizer_runs_ by free / fixed kernel, a
 * regressor handle as kernel refused, predict_cov symmetric, n_clamped_ = the set flags of clamped_; C recoverable at
 * 5962180d95). What stays here (C interface):
 *   kernels      the handle-lifetime rule: the kernel handles of Product(ConstantKernel(1.0, 'fixed'), RBF(1.0,
 *                'fixed')) are FREED before the fit (the estimator copied the specification's words at construction),
 *                and the fit still predicts as kernel=None (bit for bit in an identical library);
 *   predict_cov  the covariance alone (no second output) writes the same values as the pair (the dst count);
 *   classifier   latent_mean_and_variance's mean alone equals the pair's mean (the dst count).
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3GP_H
#define MOJOLEARN_SMOKE_P3GP_H

#include <math.h>

enum { GP3_R = MOJOLEARN_CONFORMANCE_ROWS, GP3_C = MOJOLEARN_CONFORMANCE_COLS };

static int64_t gp3_mode = -1;

/* the ridge every fit here gives: 2**-20, gp.json's alpha default and one of the two values an identical library
 * accepts (NUMERIC_IDENTICAL refuses every other nonzero ridge at fit: gaussian_process/host/gpr_oracle.mojo
 * `gpr_fit_host`, DEVIATION 1751; smoke_fam2b.h states that refusal of 0.01 as its own case). Lane SFIX-GP: this part
 * gave 0.01, so every regressor fit was refused and the 138 FAIL lines after it read unfitted or unwritten buffers. */
#define GP3_ALPHA 9.5367431640625e-07

/* a GaussianProcessRegressor(alpha=GP3_ALPHA[, kernel=handle]) fitted on the shared fixture */
static void gp3_gpr(int64_t kernel, int64_t *family, int64_t *state) {
    const char *k[2] = {"alpha", "kernel"};
    int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_ESTIMATOR};
    double nn[2] = {GP3_ALPHA, 0.0};
    int64_t ii[2] = {0, kernel};
    OK(mojolearn_estimator_new_with_handles("GaussianProcessRegressor", kernel ? 2 : 1, k, kk, nn, ii, NULL, NULL, NULL,
                                            family, state));
    OK(mojolearn_member_fit(*family, *state, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_Y, GP3_R, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0,
                            NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
}

static void gp3_predict(int64_t family, int64_t state, float *mean) {
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, mean, GP3_R, 1, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
}

/* a kernel specification by name: one scalar parameter (FLOAT) and its bounds (TEXT "fixed", or NULL: the default) */
static int64_t gp3_leaf(const char *name, const char *key, double value, const char *bounds_key, const char *bounds) {
    const char *k[2] = {key, bounds_key};
    int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT};
    double nn[2] = {value, 0.0};
    const char *tt[2] = {NULL, bounds};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(name, bounds ? 2 : 1, k, kk, nn, NULL, tt, NULL, &family, &state));
    CHECK(family == MOJOLEARN_FAMILY_GP, "%s family %lld", name, (long long)family);
    return state;
}

/* the query word of a method, as mojolearn_member_call(_named) takes it (query + 1) */
static int64_t gp3_flags(const char *est, const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method(est, method, -1, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    CHECK(query >= 0, "%s.%s has no query word", est, method);
    return query + 1;
}

/* KEPT (handle lifetime): the kernel handles freed before the fit; the fit predicts as kernel=None */
static void gp3_kernels_case(void) {
    float plain[GP3_R], by_handle[GP3_R];
    int64_t family = -1, state = 0;
    gp3_gpr(0, &family, &state);
    gp3_predict(family, state, plain);
    OK(mojolearn_member_free(family, state));

    /* Product(ConstantKernel(1.0, 'fixed'), RBF(1.0, 'fixed')): Python's kernel=None, given by handle */
    int64_t c = gp3_leaf("ConstantKernel", "constant_value", 1.0, "constant_value_bounds", "fixed");
    int64_t r = gp3_leaf("RBF", "length_scale", 1.0, "length_scale_bounds", "fixed");
    const char *pk[2] = {"k1", "k2"};
    int64_t pkk[2] = {MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_ESTIMATOR};
    double pnn[2] = {0.0, 0.0};
    int64_t pii[2] = {c, r};
    int64_t pf = -1, product = 0;
    OK(mojolearn_estimator_new_with_handles("Product", 2, pk, pkk, pnn, pii, NULL, NULL, NULL, &pf, &product));
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, c));
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, r));
    gp3_gpr(product, &family, &state);
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, product));  /* the estimator copied its words at construction */
    gp3_predict(family, state, by_handle);
    OK(mojolearn_member_free(family, state));
    for (int i = 0; i < GP3_R; i++) {
        if (gp3_mode == MOJOLEARN_MODE_FAST)
            CHECK(fabsf(plain[i] - by_handle[i]) <= 1e-5f * (1.0f + fabsf(plain[i])),
                  "kernel by handle row %d: %g, kernel=None %g", i, by_handle[i], plain[i]);
    }
    if (gp3_mode != MOJOLEARN_MODE_FAST)
        CHECK(memcmp(plain, by_handle, sizeof plain) == 0,
              "GaussianProcessRegressor(kernel=Product(ConstantKernel(1.0, 'fixed'), RBF(1.0, 'fixed'))) predicts "
              "other bits than kernel=None, which is that kernel");
}

/* KEPT (dst count): predict_cov's covariance alone writes the same values as the (cov, mean) pair */
static void gp3_regressor_case(void) {
    const char *est = "GaussianProcessRegressor";
    int64_t family = -1, state = 0, result = 0;
    gp3_gpr(0, &family, &state);
    float cov[GP3_R * GP3_R], cov_alone[GP3_R * GP3_R], mean[GP3_R];
    void *dsts[2] = {cov, mean};
    int64_t ranks[2] = {2, 1};
    int64_t cov_shape[2] = {GP3_R, GP3_R};
    int64_t mean_shape[1] = {GP3_R};
    const int64_t *shapes[2] = {cov_shape, mean_shape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t cov_flags = gp3_flags(est, "predict_cov");
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes,
                                   cov_flags, NULL, &result));
    void *alone[1] = {cov_alone};
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, alone, ranks, shapes, dtypes,
                                   cov_flags, NULL, &result));
    CHECK(memcmp(cov, cov_alone, sizeof cov) == 0, "predict_cov without the mean output writes other values");
    OK(mojolearn_member_free(family, state));
}

static void gp3_classifier_case(void) {
    const char *est = "GaussianProcessClassifier";
    int64_t family = -1, state = 0, result = 0;
    OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_Y_CODES, GP3_R, 1, MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32,
                            MOJOLEARN_CONFORMANCE_CLASSES, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    float mean[GP3_R], var[GP3_R], mean_alone[GP3_R];
    void *dsts[2] = {mean, var};
    int64_t ranks[2] = {1, 1};
    int64_t shape[1] = {GP3_R};
    const int64_t *shapes[2] = {shape, shape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
    int64_t latent = gp3_flags(est, "latent_mean_and_variance");
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, dsts, ranks, shapes, dtypes, latent,
                                   NULL, &result));
    /* lane csmoke2-b: the latent mean / variance's finiteness and sign, log_marginal_likelihood's value and its theta
       refusal and y_train_ are the member case csmoke_b.p3gp_classifier_case; the mean alone against the pair (the dst
       count, a C interface rule) stays */
    void *alone[1] = {mean_alone};
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, alone, ranks, shapes, dtypes, latent,
                                   NULL, &result));
    CHECK(memcmp(mean, mean_alone, sizeof mean) == 0, "latent mean without the variance output differs");
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3gp(void) {
    int64_t device = -1, vendor = -1;
    OK(mojolearn_core_column(&device, &vendor, &gp3_mode));
    gp3_kernels_case();
    gp3_regressor_case();
    gp3_classifier_case();
}

#endif /* MOJOLEARN_SMOKE_P3GP_H */
