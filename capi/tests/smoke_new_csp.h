/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_new_csp.h: CSP AND SPoC THROUGH C (lane new-csp, 2026-12-06). Included by capi/tests/capi_smoke.c AFTER its
 * macros (CHECK, OK, REFUSED, EXPECT_TEXT, last_error) and called as `smoke_new_csp();` from main (WIRING LINES of
 * ~/mojolearn-evidence/briefs-20261206/new-csp-RESULT.md).
 *
 * X is epochs x channels x times (rank 3): n rows of c * t floats with MOJOLEARN_X_STEPS(c). EXPECTATIONS ARE CLOSED
 * FORMS of MNE's definitions on exact data (every covariance diagonal, so every eigenproblem is solved by hand):
 *
 *   TWO CLASSES (labels 3 and 7, two epochs each, 2 channels x 4 times):
 *     class 3: ch0 = [2,-2,2,-2], ch1 = [1,1,-1,-1]  -> C_3 = diag(4, 1)    (Gram / (2 epochs x 4 times))
 *     class 7: ch0 = [1,1,-1,-1], ch1 = [3,-3,3,-3]  -> C_7 = diag(1, 9)
 *     eigh(C_3, C_3 + C_7): lambda = 4/5 (ch0, v = e0 / sqrt 5) and 1/10 (ch1, v = e1 / sqrt 10), v' B v = 1;
 *     'mutual_info' orders by |lambda - 0.5| descending: ch1 (0.4) then ch0 (0.3):
 *       filters_ = [[0, +-1/sqrt 10], [+-1/sqrt 5, 0]], patterns_ = pinv(V) = [[0, +-sqrt 10], [+-sqrt 5, 0]],
 *       eigenvalues_ = [0.1, 0.8];
 *     band power per epoch: filter 0 -> class 3: 1/10, class 7: 9/10; filter 1 -> class 3: 4/5, class 7: 1/5;
 *       mean_ = [0.5, 0.5], std_ = [0.4, 0.3] (population); transform (log None): log of the powers;
 *       log=False: (power - mean_) / std_ = [-1, 1] / [1, -1];
 *     'alternate': argsort(lambda) = [ch1, ch0]; ix[0] = the largest (ch0), ix[1] = the smallest (ch1).
 *   THREE CLASSES (the two above plus class 9: ch0 = [1,1,-1,-1], ch1 = [1,-1,1,-1] -> diag(1, 1)): every
 *     covariance diagonal, so Pham's joint diagonalizer stays I (every g12 = 0); `_normalize_eigenvectors` under the
 *     mean covariance diag(2, 11/3) gives e0 / sqrt 2 and e1 / sqrt(11/3); MNE's mutual information with class
 *     probabilities 1/3 ('concat' weighs every class by the channel count): ch0 0.068650, ch1 0.073615 -> ch1 first:
 *       filters_ = [[0, +-0.522233], [+-0.707107, 0]].
 *   SPoC (target y = s^2 = [1, 4, 9, 16]; ch0 = s [1,-1,1,-1], ch1 = [1,1,-1,-1]): per-epoch covariances
 *     diag(s^2, 1); C = diag(7.5, 1); z = (y - 7.5) / 5.678908 (population std); Cz = diag(mean(z y), mean(z)) =
 *     diag(5.678908, 0); eigh(Cz, C): 0.757188 (ch0, e0 / sqrt 7.5) and 0 (ch1, e1); |lambda| descending:
 *       filters_ = [[+-0.365148, 0], [0, +-1]], eigenvalues_ = [0.757188, 0].
 * The filters' signs are the eigensolver's (LAPACK's are arbitrary too): every check reads |value|.
 */
#ifndef MOJOLEARN_SMOKE_NEW_CSP_H
#define MOJOLEARN_SMOKE_NEW_CSP_H

#define CSP_C 2
#define CSP_T 4

/* epochs: class 3, class 3, class 7, class 7, class 9 (the three-class case reads all five) */
static const float CSP_X[5 * CSP_C * CSP_T] = {
    2, -2, 2, -2, 1, 1, -1, -1,
    2, -2, 2, -2, 1, 1, -1, -1,
    1, 1, -1, -1, 3, -3, 3, -3,
    1, 1, -1, -1, 3, -3, 3, -3,
    1, 1, -1, -1, 1, -1, 1, -1};
static const double CSP_Y[5] = {3, 3, 7, 7, 9};

/* SPoC: ch0 = s [1,-1,1,-1], ch1 = [1,1,-1,-1], s = 1, 2, 3, 4 */
static const float SPOC_X[4 * CSP_C * CSP_T] = {
    1, -1, 1, -1, 1, 1, -1, -1,
    2, -2, 2, -2, 1, 1, -1, -1,
    3, -3, 3, -3, 1, 1, -1, -1,
    4, -4, 4, -4, 1, 1, -1, -1};
static const float SPOC_Y[4] = {1, 4, 9, 16};

static int csp_close(double got, double want, double tol) {
    return fabs(fabs(got) - fabs(want)) <= tol * (1.0 + fabs(want));
}

static int64_t csp_new(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                       const double *numbers, const int64_t *integers, const char *const *texts, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, NULL, family, &state));
    return state;
}

static void csp_fit(int64_t family, int64_t state, int64_t epochs) {
    OK(mojolearn_member_fit(family, state, CSP_X, epochs, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32, CSP_Y, epochs, 1,
                            MOJOLEARN_DTYPE_F64, NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS,
                            MOJOLEARN_X_STEPS(CSP_C), 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
}

static void csp_attr(const char *est, int64_t state, const char *name, float *dst, int64_t bytes, int64_t want_rows,
                     int64_t want_cols) {
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute(est, state, name, dst, bytes, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    CHECK(rows * (cols > 0 ? cols : 1) == want_rows * (want_cols > 0 ? want_cols : 1),
          "%s %s shape %lld x %lld, want %lld x %lld", est, name, (long long)rows, (long long)cols,
          (long long)want_rows, (long long)want_cols);
}

static void smoke_new_csp(void) {
    /* ---- CSP(n_components=2), two classes, every method and attribute */
    {
        int64_t family = -1;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {2};
        int64_t integers[1] = {2};
        int64_t state = csp_new("CSP", 1, keys, kinds, numbers, integers, NULL, &family);
        csp_fit(family, state, 4);
        float filt[4], pat[4], mean[2], std_[2], ev[2];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(fabs(filt[0]) <= 1e-6 && csp_close(filt[1], 1.0 / sqrt(10.0), 1e-5)
                  && csp_close(filt[2], 1.0 / sqrt(5.0), 1e-5) && fabs(filt[3]) <= 1e-6,
              "CSP filters_ [%g %g; %g %g], want [0 %g; %g 0] up to sign", filt[0], filt[1], filt[2], filt[3],
              1.0 / sqrt(10.0), 1.0 / sqrt(5.0));
        csp_attr("CSP", state, "patterns_", pat, sizeof pat, 2, 2);
        CHECK(fabs(pat[0]) <= 1e-5 && csp_close(pat[1], sqrt(10.0), 1e-5) && csp_close(pat[2], sqrt(5.0), 1e-5)
                  && fabs(pat[3]) <= 1e-5,
              "CSP patterns_ [%g %g; %g %g], want [0 %g; %g 0] up to sign", pat[0], pat[1], pat[2], pat[3],
              sqrt(10.0), sqrt(5.0));
        csp_attr("CSP", state, "mean_", mean, sizeof mean, 1, 2);
        csp_attr("CSP", state, "std_", std_, sizeof std_, 1, 2);
        CHECK(csp_close(mean[0], 0.5, 1e-5) && csp_close(mean[1], 0.5, 1e-5) && csp_close(std_[0], 0.4, 1e-5)
                  && csp_close(std_[1], 0.3, 1e-5),
              "CSP mean_ [%g %g] std_ [%g %g], want [0.5 0.5] [0.4 0.3]", mean[0], mean[1], std_[0], std_[1]);
        csp_attr("CSP", state, "eigenvalues_", ev, sizeof ev, 1, 2);
        CHECK(csp_close(ev[0], 0.1, 1e-5) && csp_close(ev[1], 0.8, 1e-5), "CSP eigenvalues_ [%g %g], want [0.1 0.8]",
              ev[0], ev[1]);
        /* transform: log of the band power */
        float feats[8];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, CSP_X, 4, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, feats, 4, 2,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_X_STEPS(CSP_C), NULL));
        CHECK(csp_close(feats[0], log(0.1), 1e-5) && csp_close(feats[1], log(0.8), 1e-5)
                  && csp_close(feats[6], log(0.9), 1e-5) && csp_close(feats[7], log(0.2), 1e-5),
              "CSP transform [%g %g .. %g %g], want [%g %g .. %g %g]", feats[0], feats[1], feats[6], feats[7], log(0.1),
              log(0.8), log(0.9), log(0.2));
        /* inverse_transform: X (4 x 2) times patterns_' -> 4 x (2 channels x 2 components) */
        float back[16];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, feats, 4, 2, MOJOLEARN_DTYPE_F32, NULL,
                                 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, back, 4, 4,
                                 MOJOLEARN_DTYPE_F32, 0, NULL));
        /* epoch 0, channel 1, component 0: log(0.1) * sqrt(10); channel 0, component 1: log(0.8) * sqrt(5) */
        CHECK(csp_close(back[2], log(0.1) * sqrt(10.0), 1e-4) && csp_close(back[1], log(0.8) * sqrt(5.0), 1e-4),
              "CSP inverse_transform [%g %g], want %g %g up to sign", back[2], back[1], log(0.1) * sqrt(10.0),
              log(0.8) * sqrt(5.0));
        /* the digest of two fits on the same data is one digest */
        int64_t state2 = csp_new("CSP", 1, keys, kinds, numbers, integers, NULL, &family);
        csp_fit(family, state2, 4);
        char d1[128] = "", d2[128] = "";
        int64_t l1 = 0, l2 = 0;
        if (mojolearn_member_digest(family, state, d1, sizeof d1, &l1) == 0
                && mojolearn_member_digest(family, state2, d2, sizeof d2, &l2) == 0) {
            CHECK(strcmp(d1, d2) == 0, "CSP two fits, two digests: %s / %s", d1, d2);
            printf("capi_smoke: new_csp CSP digest %s\n", d1);
        } else {
            printf("capi_smoke: new_csp CSP digest refused: %s\n", last_error());
        }
        OK(mojolearn_member_free(family, state2));
        OK(mojolearn_member_free(family, state));
    }
    /* ---- CSP(log=False, component_order='alternate'): standardized features, the other order */
    {
        int64_t family = -1;
        const char *keys[3] = {"n_components", "log", "component_order"};
        int64_t kinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_BOOL, MOJOLEARN_VALUE_TEXT};
        double numbers[3] = {2, 0, 0};
        int64_t integers[3] = {2, 0, 0};
        const char *texts[3] = {NULL, NULL, "alternate"};
        int64_t state = csp_new("CSP", 3, keys, kinds, numbers, integers, texts, &family);
        csp_fit(family, state, 4);
        float filt[4];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(csp_close(filt[0], 1.0 / sqrt(5.0), 1e-5) && fabs(filt[1]) <= 1e-6 && fabs(filt[2]) <= 1e-6
                  && csp_close(filt[3], 1.0 / sqrt(10.0), 1e-5),
              "CSP(alternate) filters_ [%g %g; %g %g], want [%g 0; 0 %g]", filt[0], filt[1], filt[2], filt[3],
              1.0 / sqrt(5.0), 1.0 / sqrt(10.0));
        float feats[8];
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, CSP_X, 4, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, feats, 4, 2,
                                 MOJOLEARN_DTYPE_F32, MOJOLEARN_X_STEPS(CSP_C), NULL));
        /* filter 0 = ch0: class 3 power 0.8 -> (0.8 - 0.5) / 0.3 = 1; class 7 -> -1 */
        CHECK(fabs(feats[0] - 1.0) <= 1e-4 && fabs(feats[6] + 1.0) <= 1e-4,
              "CSP(log=False) transform [%g .. %g], want [1 .. -1]", feats[0], feats[6]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- CSP, three classes: Pham's joint diagonalization and the mutual-information order */
    {
        int64_t family = -1;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {2};
        int64_t integers[1] = {2};
        int64_t state = csp_new("CSP", 1, keys, kinds, numbers, integers, NULL, &family);
        csp_fit(family, state, 5);
        float filt[4];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(fabs(filt[0]) <= 1e-5 && csp_close(filt[1], 0.522233, 1e-5) && csp_close(filt[2], 0.707107, 1e-5)
                  && fabs(filt[3]) <= 1e-5,
              "CSP(3 classes) filters_ [%g %g; %g %g], want [0 0.522233; 0.707107 0]", filt[0], filt[1], filt[2],
              filt[3]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- CSP(reg='ledoit_wolf', cov_est='epoch'): served end to end (the values are the oracle fixtures') */
    {
        int64_t family = -1;
        const char *keys[2] = {"reg", "cov_est"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
        double numbers[2] = {0, 0};
        int64_t integers[2] = {0, 0};
        const char *texts[2] = {"ledoit_wolf", "epoch"};
        int64_t state = csp_new("CSP", 2, keys, kinds, numbers, integers, texts, &family);
        csp_fit(family, state, 4);
        float filt[4];
        csp_attr("CSP", state, "filters_", filt, sizeof filt, 2, 2);
        printf("capi_smoke: new_csp CSP(reg='ledoit_wolf', cov_est='epoch') filters_ [%g %g; %g %g]\n", filt[0],
               filt[1], filt[2], filt[3]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- SPoC(n_components=2): the target-weighted covariance */
    {
        int64_t family = -1;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {2};
        int64_t integers[1] = {2};
        int64_t state = csp_new("SPoC", 1, keys, kinds, numbers, integers, NULL, &family);
        OK(mojolearn_member_fit(family, state, SPOC_X, 4, CSP_C * CSP_T, MOJOLEARN_DTYPE_F32, SPOC_Y, 4, 1,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, MOJOLEARN_X_STEPS(CSP_C), 0,
                                NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        float filt[4], ev[2];
        csp_attr("SPoC", state, "filters_", filt, sizeof filt, 2, 2);
        CHECK(csp_close(filt[0], 0.365148, 1e-5) && fabs(filt[1]) <= 1e-6 && fabs(filt[2]) <= 1e-6
                  && csp_close(filt[3], 1.0, 1e-5),
              "SPoC filters_ [%g %g; %g %g], want [0.365148 0; 0 1]", filt[0], filt[1], filt[2], filt[3]);
        csp_attr("SPoC", state, "eigenvalues_", ev, sizeof ev, 1, 2);
        CHECK(csp_close(ev[0], 0.757188, 1e-5) && fabs(ev[1]) <= 1e-6, "SPoC eigenvalues_ [%g %g], want [0.757188 0]",
              ev[0], ev[1]);
        OK(mojolearn_member_free(family, state));
    }
    /* ---- one refusal, MNE's words (mne/decoding/csp.py CSP.__init__: `if not isinstance(n_components, int):
     * raise ValueError("n_components must be an integer.")`), at construction as MNE raises it */
    {
        int64_t family = -1, state = 0;
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_FLOAT};
        double numbers[1] = {1.5};
        REFUSED(mojolearn_estimator_new_named("CSP", 1, keys, kinds, numbers, NULL, NULL, NULL, &family, &state),
                "CSP(n_components=1.5)");
        EXPECT_TEXT("ValueError: n_components must be an integer.");
    }
    /* ---- and log=True with transform_into='csp_space' (CSP.__init__'s words) */
    {
        int64_t family = -1, state = 0;
        const char *keys[2] = {"transform_into", "log"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL};
        double numbers[2] = {0, 1};
        int64_t integers[2] = {0, 1};
        const char *texts[2] = {"csp_space", NULL};
        REFUSED(mojolearn_estimator_new_named("CSP", 2, keys, kinds, numbers, integers, texts, NULL, &family, &state),
                "CSP(transform_into='csp_space', log=True)");
        EXPECT_TEXT("ValueError: log must be a None if transform_into == \"csp_space\".");
    }
}

#endif /* MOJOLEARN_SMOKE_NEW_CSP_H */
