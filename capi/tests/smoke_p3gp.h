/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3gp.h: THE GAUSSIAN PROCESSES' PYTHON-ONLY SURFACE FROM PLAIN C (lane M-GP, pass 3 wave 1, 2026-12-06;
 * docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row M-GP). Included by capi/tests/capi_smoke.c AFTER its helpers (CHECK, OK,
 * REFUSED, EXPECT_TEXT, last_error) and conformance.h, run from main() as smoke_p3gp() (part "p3gp"). Every state is
 * made BY NAME on MOJOLEARN_DEVICE_DEFAULT and fitted on the "shared" conformance fixture (the class_y codes for the
 * classifier). Expectations are properties or the Python source's words (file:line beside each), never stored
 * numbers:
 *
 *   kernels      THE DECIDING CASE: a kernel given BY HANDLE fits as Python's same kernel. Python's kernel=None IS
 *                ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed") (bindings/mojolearn/_gp_impl.py
 *                GaussianProcessRegressor docstring "None means ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")";
 *                bindings/gp_regressor_native_door.mojo `_gpr_default_kernel`), so GaussianProcessRegressor(alpha=0.01,
 *                kernel=Product(ConstantKernel(1.0, 'fixed'), RBF(1.0, 'fixed'))) predicts the same values as
 *                GaussianProcessRegressor(alpha=0.01) (bit for bit in an identical library). The kernel handles are
 *                freed before the fit (the estimator copied the specification's words at construction). RBF(2.0)
 *                predicts otherwise. RBF(length_scale=[1, 2]) has n_dims 2, theta [log 1, log 2] and bounds
 *                [log 1e-5, log 1e5] twice (the Kernel properties, bindings/mojolearn/_gp_impl.py:146-163, with the
 *                default bounds (1e-5, 1e5), :102). The constructor's refusals in the door's words
 *                (bindings/gp_kernel_public_native_door.mojo:379, :384, :391); a GaussianProcessRegressor handle as a
 *                kernel is refused at fit in the class's words (gp.json kernel role_text).
 *   predict_cov  cov is exactly symmetric (the method's docstring, _gp_impl.py:767-768); the covariance alone (no
 *                second output) writes the same values as the pair.
 *   sample_y     the same (n_samples, random_state) draws the same values (the method's docstring, _gp_impl.py:880-
 *                882); another random_state draws others; n_samples=1.5 and random_state=-1 refused in the door's
 *                words (bindings/gpr_member_public_door.mojo:884, :893-895).
 *   lml          log_marginal_likelihood() equals log_marginal_likelihood_value_ (the door returns that field,
 *                bindings/gpr_member_public_door.mojo:981); eval_gradient=True without theta, and a theta of the wrong
 *                length, refused in the door's words (:965-966, :944-945).
 *   clamped      predict_std leaves clamped_ (one flag per row) and n_clamped_ (their count) (_gp_impl.py:651-656).
 *   classifier   latent_mean_and_variance: two outputs, the variance non-negative; the mean alone equals the pair's
 *                mean; log_marginal_likelihood() equals log_marginal_likelihood_value_
 *                (bindings/gpc_member_public_door.mojo:666); a theta refused in the door's words (:653-655);
 *                y_train_ is the binary model's 0 / 1 targets: the fixture's codes.
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3GP_H
#define MOJOLEARN_SMOKE_P3GP_H

#include <math.h>

enum { GP3_R = MOJOLEARN_CONFORMANCE_ROWS, GP3_C = MOJOLEARN_CONFORMANCE_COLS };

static int64_t gp3_mode = -1;

/* a GaussianProcessRegressor(alpha=0.01[, kernel=handle]) fitted on the shared fixture */
static void gp3_gpr(int64_t kernel, int64_t *family, int64_t *state) {
    const char *k[2] = {"alpha", "kernel"};
    int64_t kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_ESTIMATOR};
    double nn[2] = {0.01, 0.0};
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

/* one attribute as float64 words */
static void gp3_attr(const char *est, int64_t state, const char *name, double *dst, int64_t cap, int64_t *count) {
    int64_t rows = 0, cols = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, dst, cap * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64,
                                     &rows, &cols, &t));
    *count = rows * (cols > 0 ? cols : 1);
}

static void gp3_kernels_case(void) {
    float plain[GP3_R], by_handle[GP3_R], other[GP3_R];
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

    int64_t r2 = gp3_leaf("RBF", "length_scale", 2.0, "length_scale_bounds", "fixed");
    gp3_gpr(r2, &family, &state);
    gp3_predict(family, state, other);
    int differs = 0;
    for (int i = 0; i < GP3_R; i++) differs |= other[i] != plain[i];
    CHECK(differs, "GaussianProcessRegressor(kernel=RBF(2.0)) predicts as the default kernel");
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, r2));

    /* RBF(length_scale=[1, 2]): n_dims 2, theta [log 1, log 2], bounds the default pair's logs, twice */
    double scales[2] = {1.0, 2.0};
    const double *tuples[1] = {scales};
    const char *lk[1] = {"length_scale"};
    int64_t lkk[1] = {MOJOLEARN_VALUE_NUMBERS};
    double lnn[1] = {0.0};
    int64_t lii[1] = {2};
    int64_t lf = -1, ard = 0, count = 0;
    double words[8];
    OK(mojolearn_estimator_new_named("RBF", 1, lk, lkk, lnn, lii, NULL, tuples, &lf, &ard));
    gp3_attr("RBF", ard, "n_dims", words, 8, &count);
    CHECK(count == 1 && words[0] == 2.0, "RBF([1, 2]).n_dims %g", words[0]);
    gp3_attr("RBF", ard, "theta", words, 8, &count);
    CHECK(count == 2 && words[0] == 0.0 && fabs(words[1] - log(2.0)) <= 1e-15,
          "RBF([1, 2]).theta [%g, %g]", words[0], words[1]);
    gp3_attr("RBF", ard, "bounds", words, 8, &count);
    CHECK(count == 4 && fabs(words[0] - log(1e-5)) <= 1e-12 && fabs(words[1] - log(1e5)) <= 1e-12
              && words[2] == words[0] && words[3] == words[1],
          "RBF([1, 2]).bounds [[%g, %g], [%g, %g]]", words[0], words[1], words[2], words[3]);
    /* one pair per length scale, but three pairs for two scales: the door's words */
    double pairs[6] = {1e-3, 1e3, 1e-3, 1e3, 1e-3, 1e3};
    const double *ptuples[2] = {scales, pairs};
    const char *bk[2] = {"length_scale", "length_scale_bounds"};
    int64_t bkk[2] = {MOJOLEARN_VALUE_NUMBERS, MOJOLEARN_VALUE_ARRAY};
    double bnn[2] = {0.0, 2.0};
    int64_t bii[2] = {2, 6};
    int64_t bf = -1, bs = 0;
    REFUSED(mojolearn_estimator_new_named("RBF", 2, bk, bkk, bnn, bii, NULL, ptuples, &bf, &bs),
            "RBF bounds of three pairs for two length scales");
    EXPECT_TEXT("ValueError: GP kernel bounds must be a pair or one pair per hyperparameter");
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, ard));

    const char *ck[1] = {"constant_value_bounds"};
    int64_t ckk[1] = {MOJOLEARN_VALUE_TEXT};
    double cnn[1] = {0.0};
    const char *ctt[1] = {"bogus"};
    REFUSED(mojolearn_estimator_new_named("ConstantKernel", 1, ck, ckk, cnn, NULL, ctt, NULL, &bf, &bs),
            "ConstantKernel(constant_value_bounds='bogus')");
    EXPECT_TEXT("ValueError: GP kernel bounds must be a pair or 'fixed'");
    double reversed[2] = {2.0, 1.0};
    const double *rtuples[1] = {reversed};
    int64_t rkk[1] = {MOJOLEARN_VALUE_NUMBERS};
    int64_t rii[1] = {2};
    REFUSED(mojolearn_estimator_new_named("WhiteKernel", 1, (const char *[]){"noise_level_bounds"}, rkk, cnn, rii, NULL,
                                          rtuples, &bf, &bs), "WhiteKernel(noise_level_bounds=(2.0, 1.0))");
    EXPECT_TEXT("ValueError: every GP kernel bound must be finite and positive with low <= high");

    /* a regressor's handle is no kernel: refused at fit (the kernel's stage) in the class's words */
    int64_t gf = -1, inner = 0;
    OK(mojolearn_estimator_new_named("GaussianProcessRegressor", 0, NULL, NULL, NULL, NULL, NULL, NULL, &gf, &inner));
    const char *kk1[1] = {"kernel"};
    int64_t ke[1] = {MOJOLEARN_VALUE_ESTIMATOR};
    int64_t ki[1] = {inner};
    OK(mojolearn_estimator_new_with_handles("GaussianProcessRegressor", 1, kk1, ke, cnn, ki, NULL, NULL, NULL, &family,
                                            &state));
    REFUSED(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C, MOJOLEARN_DTYPE_F32,
                                 MOJOLEARN_CONFORMANCE_Y, GP3_R, 1, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0,
                                 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL),
            "a GaussianProcessRegressor handle as a kernel");
    EXPECT_TEXT("TypeError: mojolearn GaussianProcessRegressor: kernel must be a composition of mojolearn's RBF, "
                "Matern, ConstantKernel and WhiteKernel (a scikit-learn kernel object carries bounds and a theta this "
                "implementation deliberately has no use for; DEVIATION 1761)");
    OK(mojolearn_member_free(family, state));
    OK(mojolearn_member_free(gf, inner));
}

static void gp3_regressor_case(void) {
    const char *est = "GaussianProcessRegressor";
    int64_t family = -1, state = 0, result = 0, count = 0;
    gp3_gpr(0, &family, &state);

    /* predict_cov: cov [n, n] and the mean [n]; cov exactly symmetric; the covariance alone the same values */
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
    for (int i = 0; i < GP3_R; i++)
        for (int j = 0; j < GP3_R; j++)
            CHECK(cov[i * GP3_R + j] == cov[j * GP3_R + i], "predict_cov is not symmetric at (%d, %d)", i, j);
    void *alone[1] = {cov_alone};
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, alone, ranks, shapes, dtypes,
                                   cov_flags, NULL, &result));
    CHECK(memcmp(cov, cov_alone, sizeof cov) == 0, "predict_cov without the mean output writes other values");

    /* sample_y(n_samples=3, random_state=7): the same draws twice, others for random_state=8 */
    enum { S = 3 };
    float draws[GP3_R * S], again[GP3_R * S], seeded[GP3_R * S];
    void *sd[1] = {draws};
    int64_t srank[1] = {2};
    int64_t sshape[2] = {GP3_R, S};
    const int64_t *sshapes[1] = {sshape};
    const char *sk[2] = {"n_samples", "random_state"};
    int64_t skk[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double snn[2] = {S, 7};
    int64_t sii[2] = {S, 7};
    int64_t sample_flags = gp3_flags(est, "sample_y");
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 2, sk, skk, snn, sii, NULL, NULL,
                                   NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, sd, srank, sshapes, dtypes, sample_flags,
                                   NULL, &result));
    sd[0] = again;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 2, sk, skk, snn, sii, NULL, NULL,
                                   NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, sd, srank, sshapes, dtypes, sample_flags,
                                   NULL, &result));
    CHECK(memcmp(draws, again, sizeof draws) == 0, "sample_y with one random_state draws two different samples");
    sii[1] = 8;
    snn[1] = 8;
    sd[0] = seeded;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 2, sk, skk, snn, sii, NULL, NULL,
                                   NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, sd, srank, sshapes, dtypes, sample_flags,
                                   NULL, &result));
    CHECK(memcmp(draws, seeded, sizeof draws) != 0, "sample_y draws the same values for random_state 7 and 8");
    const char *nk[1] = {"n_samples"};
    int64_t nkk[1] = {MOJOLEARN_VALUE_FLOAT};
    double nnn[1] = {1.5};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                        MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 1, nk, nkk, nnn, NULL, NULL,
                                        NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, sd, srank, sshapes, dtypes,
                                        sample_flags, NULL, &result), "sample_y(n_samples=1.5)");
    EXPECT_TEXT("TypeError: mojolearn GaussianProcessRegressor: n_samples must be an int");
    const char *rk[1] = {"random_state"};
    int64_t rkk[1] = {MOJOLEARN_VALUE_INT};
    double rnn[1] = {-1};
    int64_t rii[1] = {-1};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                        MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 1, rk, rkk, rnn, rii, NULL,
                                        NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, sd, srank, sshapes, dtypes,
                                        sample_flags, NULL, &result), "sample_y(random_state=-1)");
    EXPECT_TEXT("mojolearn GaussianProcessRegressor: sample_y needs random_state to be an int in [0, 2**64), got -1; "
                "it is the key of every draw (DEVIATION 2793)");

    /* log_marginal_likelihood(): a RESULT whose log_likelihood is log_marginal_likelihood_value_ */
    int64_t lml_flags = gp3_flags(est, "log_marginal_likelihood");
    double value[8], stored[8];
    int64_t rows = 0, cols = 0, dt = -1;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0, 0, 0,
                                   NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                   NULL, NULL, NULL, lml_flags, NULL, &result));
    CHECK(result != 0, "log_marginal_likelihood kept no RESULT");
    if (result != 0) {
        OK(mojolearn_result_get(result, "log_likelihood", value, (int64_t)sizeof value, MOJOLEARN_DTYPE_F64, &rows,
                                &cols, &dt));
        gp3_attr(est, state, "log_marginal_likelihood_value_", stored, 8, &count);
        CHECK(rows * (cols > 0 ? cols : 1) == 1 && value[0] == stored[0],
              "log_marginal_likelihood() %.17g, log_marginal_likelihood_value_ %.17g", value[0], stored[0]);
        OK(mojolearn_result_free(result));
    }
    const char *ek[1] = {"eval_gradient"};
    int64_t ekk[1] = {MOJOLEARN_VALUE_BOOL};
    double enn[1] = {1.0};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0, 0,
                                        1, ek, ekk, enn, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                        NULL, NULL, NULL, NULL, lml_flags, NULL, &result),
            "log_marginal_likelihood(eval_gradient=True) without a theta");
    EXPECT_TEXT("mojolearn GaussianProcessRegressor: eval_gradient=True needs a theta, scikit-learn's rule "
                "(_gpr.py:582)");
    /* the default kernel is fixed: n_dims 0, so a one-entry theta is refused */
    double one[1] = {0.0};
    const double *ttuples[1] = {one};
    const char *tk[1] = {"theta"};
    int64_t tkk[1] = {MOJOLEARN_VALUE_NUMBERS};
    double tnn[1] = {0.0};
    int64_t tii[1] = {1};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0, 0,
                                        1, tk, tkk, tnn, tii, NULL, ttuples, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                        NULL, NULL, NULL, NULL, lml_flags, NULL, &result), "a theta of the wrong length");
    EXPECT_TEXT("mojolearn GaussianProcessRegressor: theta has 1 entries, kernel_ has 0 free hyperparameters");

    /* predict_std leaves clamped_ (one flag per row) and n_clamped_ (their count) */
    float std[GP3_R];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_STD, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                             MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, std, GP3_R, 1, MOJOLEARN_DTYPE_F32, 0,
                             NULL));
    double flags[GP3_R], n_clamped[1];
    gp3_attr(est, state, "clamped_", flags, GP3_R, &count);
    CHECK(count == GP3_R, "clamped_ has %lld flags for %d rows", (long long)count, GP3_R);
    int set = 0;
    for (int i = 0; i < GP3_R && count == GP3_R; i++) set += flags[i] != 0.0;
    gp3_attr(est, state, "n_clamped_", n_clamped, 1, &count);
    CHECK(count == 1 && n_clamped[0] == (double)set, "n_clamped_ %g, clamped_ has %d set", n_clamped[0], set);
    OK(mojolearn_member_free(family, state));
}

static void gp3_classifier_case(void) {
    const char *est = "GaussianProcessClassifier";
    int64_t family = -1, state = 0, result = 0, count = 0;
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
    for (int i = 0; i < GP3_R; i++)
        CHECK(isfinite(mean[i]) && isfinite(var[i]) && var[i] >= 0.0f, "latent row %d: mean %g var %g", i, mean[i],
              var[i]);
    void *alone[1] = {mean_alone};
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C,
                                   MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                   NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, alone, ranks, shapes, dtypes, latent,
                                   NULL, &result));
    CHECK(memcmp(mean, mean_alone, sizeof mean) == 0, "latent mean without the variance output differs");

    int64_t lml_flags = gp3_flags(est, "log_marginal_likelihood");
    double value[4], stored[4];
    int64_t rows = 0, cols = 0, dt = -1;
    OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0, 0, 0,
                                   NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                   NULL, NULL, NULL, lml_flags, NULL, &result));
    CHECK(result != 0, "GaussianProcessClassifier.log_marginal_likelihood kept no RESULT");
    if (result != 0) {
        OK(mojolearn_result_get(result, "log_likelihood", value, (int64_t)sizeof value, MOJOLEARN_DTYPE_F64, &rows,
                                &cols, &dt));
        gp3_attr(est, state, "log_marginal_likelihood_value_", stored, 4, &count);
        CHECK(count == 1 && value[0] == stored[0], "log_marginal_likelihood() %.17g, log_marginal_likelihood_value_ "
              "%.17g", value[0], stored[0]);
        OK(mojolearn_result_free(result));
    }
    double one[1] = {0.0};
    const double *ttuples[1] = {one};
    const char *tk[1] = {"theta"};
    int64_t tkk[1] = {MOJOLEARN_VALUE_NUMBERS};
    double tnn[1] = {0.0};
    int64_t tii[1] = {1};
    REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0, 0,
                                        1, tk, tkk, tnn, tii, NULL, ttuples, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                        NULL, NULL, NULL, NULL, lml_flags, NULL, &result),
            "GaussianProcessClassifier.log_marginal_likelihood(theta)");
    EXPECT_TEXT("NotImplementedError: mojolearn GaussianProcessClassifier: log_marginal_likelihood(theta) at other "
                "hyperparameters is refused; it serves the optimizer, which is refused (DEVIATION 1761)");

    double targets[GP3_R];
    gp3_attr(est, state, "y_train_", targets, GP3_R, &count);
    CHECK(count == GP3_R, "y_train_ has %lld entries for %d rows", (long long)count, GP3_R);
    for (int i = 0; i < GP3_R && count == GP3_R; i++)
        CHECK(targets[i] == (double)MOJOLEARN_CONFORMANCE_Y_CODES[i], "y_train_[%d] %g, code %d", i, targets[i],
              MOJOLEARN_CONFORMANCE_Y_CODES[i]);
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
