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
 *                bindings/gp_regressor_native_door.mojo `_gpr_default_kernel`), so GaussianProcessRegressor(alpha=2**-20,
 *                kernel=Product(ConstantKernel(1.0, 'fixed'), RBF(1.0, 'fixed'))) predicts the same values as
 *                GaussianProcessRegressor(alpha=2**-20) (bit for bit in an identical library). The kernel handles are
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
 *   audit        (audit-p3-m-gp) a pair's theta / bounds are k1's then k2's, a fixed operand giving none; Sum is
 *                commutative to the bit; optimizer_runs_ has one row for a free kernel and none for a fixed one;
 *                Matern judges nu before its bounds; a None scalar, a str theta and an unfitted predict are refused in
 *                the doors' words; sample_y without keywords is sample_y(n_samples=1, random_state=0).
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

    /* lane csmoke2-b: RBF([1, 2])'s n_dims / theta / bounds, its three bound pairs for two scales, ConstantKernel's
       'bogus' bounds and WhiteKernel's reversed bounds are the member cases csmoke_b.p3gp_kernels_case_rbf_ard,
       _rbf_three_bound_pairs, _constant_bounds_text, _white_bounds_reversed */
    double scales[2] = {1.0, 2.0};
    const double *tuples[1] = {scales};
    const char *lk[1] = {"length_scale"};
    int64_t lkk[1] = {MOJOLEARN_VALUE_NUMBERS};
    double lnn[1] = {0.0};
    int64_t lii[1] = {2};
    int64_t count = 0;
    double cnn[1] = {0.0};

    /* audit-p3-m-gp: a PAIR's theta and bounds are k1's then k2's (Python's _Combined._hyper(): a._hyper() +
       b._hyper(), bindings/mojolearn/_gp_impl.py:438-439), a "fixed" operand contributing none (Kernel docstring,
       :124): Sum(RBF([1, 2]), ConstantKernel(3.0, constant_value_bounds=(0.5, 7.0))) has n_dims 3, theta
       [log 1, log 2, log 3], bounds [[log 1e-5, log 1e5] x 2, [log 0.5, log 7]]; Product(ConstantKernel(3.0,
       'fixed'), RBF([1, 2])) has n_dims 2, theta [log 1, log 2] */
    {
        int64_t rf = -1, rbf12 = 0;
        OK(mojolearn_estimator_new_named("RBF", 1, lk, lkk, lnn, lii, NULL, tuples, &rf, &rbf12));
        double cb[2] = {0.5, 7.0};
        const double *ctuples[2] = {NULL, cb};
        const char *c3k[2] = {"constant_value", "constant_value_bounds"};
        int64_t c3kk[2] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_NUMBERS};
        double c3nn[2] = {3.0, 0.0};
        int64_t c3ii[2] = {0, 2};
        int64_t cf = -1, c3 = 0;
        OK(mojolearn_estimator_new_named("ConstantKernel", 2, c3k, c3kk, c3nn, c3ii, NULL, ctuples, &cf, &c3));
        int64_t sii2[2] = {rbf12, c3};
        int64_t sf = -1, sum = 0;
        OK(mojolearn_estimator_new_with_handles("Sum", 2, pk, pkk, pnn, sii2, NULL, NULL, NULL, &sf, &sum));
        double sw[8];
        gp3_attr("Sum", sum, "n_dims", sw, 8, &count);
        CHECK(count == 1 && sw[0] == 3.0, "Sum(RBF([1, 2]), ConstantKernel(3.0)).n_dims %g", sw[0]);
        gp3_attr("Sum", sum, "theta", sw, 8, &count);
        CHECK(count == 3 && sw[0] == 0.0 && fabs(sw[1] - log(2.0)) <= 1e-15 && fabs(sw[2] - log(3.0)) <= 1e-15,
              "Sum(RBF([1, 2]), ConstantKernel(3.0)).theta [%g, %g, %g]: k1's then k2's", sw[0], sw[1], sw[2]);
        gp3_attr("Sum", sum, "bounds", sw, 8, &count);
        CHECK(count == 6 && fabs(sw[0] - log(1e-5)) <= 1e-12 && fabs(sw[3] - log(1e5)) <= 1e-12
                  && fabs(sw[4] - log(0.5)) <= 1e-15 && fabs(sw[5] - log(7.0)) <= 1e-15,
              "Sum(RBF([1, 2]), ConstantKernel(3.0, (0.5, 7))).bounds: k1's two pairs, then k2's");
        int64_t cfix = gp3_leaf("ConstantKernel", "constant_value", 3.0, "constant_value_bounds", "fixed");
        int64_t pii2[2] = {cfix, rbf12};
        int64_t prf = -1, prod = 0;
        OK(mojolearn_estimator_new_with_handles("Product", 2, pk, pkk, pnn, pii2, NULL, NULL, NULL, &prf, &prod));
        gp3_attr("Product", prod, "theta", sw, 8, &count);
        CHECK(count == 2 && sw[0] == 0.0 && fabs(sw[1] - log(2.0)) <= 1e-15,
              "Product(ConstantKernel(3.0, 'fixed'), RBF([1, 2])).theta: the fixed operand gives no entry");
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, prod));
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, cfix));
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, sum));
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, c3));
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, rbf12));
    }

    /* audit-p3-m-gp: a Sum's value is commutative (K = K1 + K2 cell by cell, IEEE addition commutes), so
       Sum(RBF(1.5, 'fixed'), WhiteKernel(0.1, 'fixed')) and Sum(WhiteKernel, RBF) predict the same bits; a table
       spliced in the wrong order (nodes, targets, scales) fits another kernel or is refused by the member */
    {
        float ab[GP3_R], ba[GP3_R];
        int64_t rb = gp3_leaf("RBF", "length_scale", 1.5, "length_scale_bounds", "fixed");
        int64_t wh = gp3_leaf("WhiteKernel", "noise_level", 0.1, "noise_level_bounds", "fixed");
        int64_t order[2][2] = {{rb, wh}, {wh, rb}};
        float *into[2] = {ab, ba};
        for (int o = 0; o < 2; o++) {
            int64_t sf = -1, sum = 0;
            OK(mojolearn_estimator_new_with_handles("Sum", 2, pk, pkk, pnn, order[o], NULL, NULL, NULL, &sf, &sum));
            gp3_gpr(sum, &family, &state);
            gp3_predict(family, state, into[o]);
            OK(mojolearn_member_free(family, state));
            OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, sum));
        }
        for (int i = 0; i < GP3_R; i++)
            if (gp3_mode == MOJOLEARN_MODE_FAST)
                CHECK(fabsf(ab[i] - ba[i]) <= 1e-5f * (1.0f + fabsf(ab[i])), "Sum(RBF, White) row %d: %g, "
                      "Sum(White, RBF) %g", i, ab[i], ba[i]);
        if (gp3_mode != MOJOLEARN_MODE_FAST)
            CHECK(memcmp(ab, ba, sizeof ab) == 0, "Sum(RBF, WhiteKernel) and Sum(WhiteKernel, RBF) predict other bits");
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, rb));
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, wh));
    }

    /* audit-p3-m-gp: optimizer='fmin_l_bfgs_b' runs only over a FREE hyperparameter (the door's `optimizer is not
       None and len(free.values) > 0`, bindings/gpr_member_public_door.mojo:136; optimizer_runs_ "Empty when
       optimizer=None or the kernel has no free hyperparameter", one run without restarts, _gp_impl.py:636-641):
       kernel=RBF(1.0) keeps one (iterations, evaluations, stop, lml) row, kernel=RBF(1.0, 'fixed') none */
    {
        const char *ok[3] = {"alpha", "kernel", "optimizer"};
        int64_t okk[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_ESTIMATOR, MOJOLEARN_VALUE_TEXT};
        double onn[3] = {GP3_ALPHA, 0.0, 0.0};
        const char *ott[3] = {NULL, NULL, "fmin_l_bfgs_b"};
        int64_t free_rbf = gp3_leaf("RBF", "length_scale", 1.0, "length_scale_bounds", NULL);
        int64_t fixed_rbf = gp3_leaf("RBF", "length_scale", 1.0, "length_scale_bounds", "fixed");
        int64_t which[2] = {free_rbf, fixed_rbf};
        int64_t want[2] = {4, 0};
        double runs[64];
        for (int w = 0; w < 2; w++) {
            int64_t oii[3] = {0, which[w], 0};
            OK(mojolearn_estimator_new_with_handles("GaussianProcessRegressor", 3, ok, okk, onn, oii, ott, NULL, NULL,
                                                    &family, &state));
            OK(mojolearn_member_fit(family, state, MOJOLEARN_CONFORMANCE_X, GP3_R, GP3_C, MOJOLEARN_DTYPE_F32,
                                    MOJOLEARN_CONFORMANCE_Y, GP3_R, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                    MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL,
                                    NULL));
            gp3_attr("GaussianProcessRegressor", state, "optimizer_runs_", runs, 64, &count);
            CHECK(count == want[w], "optimizer_runs_ holds %lld words for the %s kernel, want %lld", (long long)count,
                  w == 0 ? "free" : "fixed", (long long)want[w]);
            OK(mojolearn_member_free(family, state));
        }
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, free_rbf));
        OK(mojolearn_member_free(MOJOLEARN_FAMILY_GP, fixed_rbf));
    }

    /* lane csmoke2-b: Matern judging nu before its bounds and ConstantKernel(constant_value=None) are the member cases
       csmoke_b.p3gp_kernels_case_matern_nu_first and _constant_none */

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
    /* lane csmoke2-b: the unfitted predict refusal, sample_y's draws and refusals and log_marginal_likelihood's value
       and refusals are the member cases csmoke_b.p3gp_regressor_case_unfitted_predict and _sample_y_and_lml; what stays:
       predict_cov's symmetry (FORM NEEDED TRANSPOSE), the covariance alone against the pair (the dst count, a C
       interface rule) and clamped_ / n_clamped_ (FORM NEEDED COUNT) */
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
