/* SPDX-License-Identifier: Apache-2.0 */
/* smoke_p3xdec: lane M-XDEC of pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1): what the XDECOMP, DECOMPOSITION and
 * PLS estimators served only through Python, now through the C library.
 *
 * Lane conv-b (2026-12-09) moved the fit_loop_, ALS query, LDA, NMF custom, FastICA fun_args, MinCovDet, Isomap, MDS and
 * PCA input_copied_ checks to member cases conv_b.p3xdec_* of capi/tests/member_cases_conv_b.json (recoverable at
 * 5962180d95). What stays here:
 *   FactorAnalysis get_covariance @ get_precision ~ identity (a matrix product of two outputs: no case form)
 *   get_feature_names_out (FactorAnalysis, GaussianRandomProjection, PCA; decision (a), W1C-CORE: the names RESULT
 *     through mojolearn_member_call_named, smoke_fam2d.h smoke_names_call: the C interface's names form)
 *   PLSRegression fit_transform: (x_scores, y_scores) through mojolearn_member_call_named n_dst 2; one dst refused
 *     (the C interface's dst forms)
 * Included by capi/tests/capi_smoke.c after its OK / REFUSED / CHECK / EXPECT_TEXT / last_error (the wiring lane's
 * include line); run as part "p3xdec". */
#ifndef MOJOLEARN_SMOKE_P3XDEC_H
#define MOJOLEARN_SMOKE_P3XDEC_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define P3XDEC_I MOJOLEARN_VALUE_INT
#define P3XDEC_ROWS MOJOLEARN_CONFORMANCE_ROWS
#define P3XDEC_COLS MOJOLEARN_CONFORMANCE_COLS

static int p3xdec_has(const char *text, const char *part) { return strstr(text, part) != NULL; }

/* a state by name from n named values (integers / texts / tuples may be NULL) */
static int64_t p3xdec_new(const char *est, int64_t n, const char *const *keys, const int64_t *kinds,
                          const double *numbers, const int64_t *integers, const char *const *texts,
                          const double *const *tuples, int64_t *family, int64_t *state) {
    *state = 0;
    return mojolearn_estimator_new_named(est, n, keys, kinds, numbers, integers, texts, tuples, family, state);
}

/* a fit of the shared fixture, no y */
static int64_t p3xdec_fit(int64_t family, int64_t state, const float *x) {
    return mojolearn_member_fit(family, state, x, P3XDEC_ROWS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                                NULL, NULL, NULL, NULL);
}

static void smoke_p3xdec(void) {
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    int64_t family = -1, state = 0;

    /* ---- FactorAnalysis: covariance @ precision ~ identity, get_feature_names_out ---- */
    {
        const char *k[1] = {"n_components"};
        int64_t kk[1] = {P3XDEC_I};
        double nn[1] = {1};
        OK(p3xdec_new("FactorAnalysis", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        /* get_covariance / get_precision: X-less TRANSFORM queries 1 and 2 (flags query + 1), d x d */
        float cov[P3XDEC_COLS * P3XDEC_COLS], prec[P3XDEC_COLS * P3XDEC_COLS];
        double unused = NAN;
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, cov, P3XDEC_COLS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                 1 + 1, &unused));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, prec, P3XDEC_COLS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                 2 + 1, &unused));
        /* (symmetry: member case conv_b.p3xdec_fit_loop) */
        for (int i = 0; i < P3XDEC_COLS; i++) {
            for (int j = 0; j < P3XDEC_COLS; j++) {
                double dot = 0.0;
                for (int k2 = 0; k2 < P3XDEC_COLS; k2++)
                    dot += (double)cov[i * P3XDEC_COLS + k2] * (double)prec[k2 * P3XDEC_COLS + j];
                CHECK(fabs(dot - (i == j ? 1.0 : 0.0)) < 1e-3, "FactorAnalysis covariance @ precision [%d,%d] = %g", i,
                      j, dot);
            }
        }
        /* get_feature_names_out (served since decision (a), W1C-CORE): n_components_ = 1 name, factoranalysis0 */
        CHECK(smoke_names_call("FactorAnalysis", family, state, 1) == 1, "FactorAnalysis.get_feature_names_out: %s",
              last_error());
        OK(mojolearn_member_free(family, state));
    }

    /* ---- random projections: get_feature_names_out ---- */
    {
        const char *k[2] = {"n_components", "random_state"};
        int64_t kk[2] = {P3XDEC_I, P3XDEC_I};
        double nn[2] = {2, 5};
        OK(p3xdec_new("GaussianRandomProjection", 2, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        /* lane SFIX-RESTORE: the count, and the core's words only when the call was refused */
        int64_t grp_names = smoke_names_call("GaussianRandomProjection", family, state, 2);
        CHECK(grp_names == 2, "GaussianRandomProjection.get_feature_names_out: %lld names%s%s", (long long)grp_names,
              grp_names < 0 ? ": " : "", grp_names < 0 ? last_error() : "");
        OK(mojolearn_member_free(family, state));
    }

    /* ---- PCA get_feature_names_out; PLSRegression's dst forms ---- */
    {
        const char *k[1] = {"n_components"};
        int64_t kk[1] = {P3XDEC_I};
        double nn[1] = {2};
        OK(p3xdec_new("PCA", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        CHECK(smoke_names_call("PCA", family, state, 2) == 2, "PCA.get_feature_names_out: %s", last_error());
        OK(mojolearn_member_free(family, state));
        double one[1] = {1};
        OK(p3xdec_new("PLSRegression", 1, k, kk, one, NULL, NULL, NULL, &family, &state));
        float scores[P3XDEC_ROWS];
        /* fit_transform is served since lane lack-b2 W4 (rt-classical: this asserted "is not served yet"): Python's
           (x_scores, y_scores) tuple, so ONE dst (mojolearn_member_fit's fit_output) is refused in the C API's words */
        REFUSED(mojolearn_member_fit(family, state, fx, P3XDEC_ROWS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                     MOJOLEARN_CONFORMANCE_Y, P3XDEC_ROWS, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                                     MOJOLEARN_DTYPE_F32, 0, 0, MOJOLEARN_OP_TRANSFORM, scores, P3XDEC_ROWS, 1,
                                     MOJOLEARN_DTYPE_F32, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "PLSRegression.fit_transform with one dst");
        CHECK(p3xdec_has(last_error(), "n_dst 2"), "PLSRegression.fit_transform with one dst: %s", last_error());
        /* both outputs through mojolearn_member_call_named op FIT (flags = the fit_output, n_dst 2) */
        float yscores[P3XDEC_ROWS];
        for (int i = 0; i < P3XDEC_ROWS; i++) scores[i] = yscores[i] = NAN;
        void *pls_dsts[2] = {scores, yscores};
        int64_t pls_ranks[2] = {2, 2};
        int64_t pls_shape[2] = {P3XDEC_ROWS, 1};
        const int64_t *pls_shapes[2] = {pls_shape, pls_shape};
        int64_t pls_dtypes[2] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
        double unused = NAN;
        OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_FIT, fx, P3XDEC_ROWS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                       MOJOLEARN_CONFORMANCE_Y, P3XDEC_ROWS, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                                       NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 2, pls_dsts,
                                       pls_ranks, pls_shapes, pls_dtypes, MOJOLEARN_OP_TRANSFORM, &unused, NULL));
        int finite = 1;
        for (int i = 0; i < P3XDEC_ROWS; i++) finite = finite && isfinite(scores[i]) && isfinite(yscores[i]);
        CHECK(finite, "PLSRegression.fit_transform: x_scores and y_scores all finite");
        OK(mojolearn_member_free(family, state));
    }
}

#endif /* MOJOLEARN_SMOKE_P3XDEC_H */
