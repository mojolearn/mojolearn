/* SPDX-License-Identifier: Apache-2.0 */
/* smoke_p3xdec: lane M-XDEC of pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1): what the XDECOMP, DECOMPOSITION and
 * PLS estimators served only through Python, now through the C library, each case by name with non-default values,
 * its outputs checked by a property or the Python source's words (file:line in the case):
 *
 *   fit_loop_ of NMF, FastICA, FactorAnalysis, AlternatingLeastSquares: (iterations, milliseconds), iterations ==
 *     n_iter_ (ALS: the `iterations` sweeps), milliseconds >= 0 (the Python door's tuple,
 *     bindings/member_xdecomp_boundary_door.mojo `FitLoop(iterations, loop_ns, True)`)
 *   LatentDirichletAllocation.partial_fit: the state's own partial fit; n_batch_iter_ grows by one per batch of
 *     fewer rows than batch_size; two states fed the same batches hold the same components_; batch_size=0 refused at
 *     partial_fit in the door's words (bindings/lda_native_door.mojo:136)
 *   NMF init='custom': W and H as fit keywords (ARRAY values); n_components_ is H's rows; two fits from the same W
 *     and H hold the same components_; a custom fit without them, and mismatched shapes, refused in words
 *     (x_decomp/nmf_native_run.mojo:86)
 *   FastICA fun_args: {'alpha': 1.0} fits components_ equal to the default's; {'alpha': 3.0} refused "alpha must be in
 *     [1,2]" and fun_args=5 "AttributeError: 'int' object has no attribute 'get'" (the door's `_ica_words`,
 *     bindings/member_xdecomp_boundary_door.mojo:430-436); fun='exp' does not read fun_args
 *   random projections: inverse_transform without compute_inverse_components (the kept pseudo-inverse) finite; its
 *     inverse_components_ refused in Python's missing-attribute words
 *   FactorAnalysis get_covariance / get_precision (X-less queries): symmetric, covariance @ precision ~ identity;
 *     loglike_ holds n_iter_ values
 *   MinCovDet get_precision == precision_; mahalanobis(X_train) ~ dist_ (scikit-learn's reweight_covariance sets
 *     dist_ to those distances)
 *   LatentDirichletAllocation perplexity (a SCORE query) > 0, sub_sampling=False the same value; transform rows sum
 *     to 1 with normalize (default) and the keyword normalize=True gives the same bytes
 *   Isomap reconstruction_error (an X-less SCORE query) finite and >= 0; MDS n_iter_ >= 1, MDS fit(init=array)
 *   AlternatingLeastSquares training_loss_ (iterations values; refused without calculate_training_loss);
 *     similar_items / recommend as RESULT methods (lane AUDIT-P3-M-XDEC), their refusals in the door's words
 *   LatentDirichletAllocation batch_size read where the door reads it (online fit, partial_fit), NMF n_components
 *     unread under init='custom', FastICA fun_args array named 'numpy.ndarray' (lane AUDIT-P3-M-XDEC)
 *   get_feature_names_out (FactorAnalysis, GaussianRandomProjection, PCA; decision (a), W1C-CORE: the names RESULT
 *     through mojolearn_member_call_named, smoke_fam2d.h smoke_names_call), PCA input_copied_ (one byte, as stored)
 *   PLSRegression fit_transform: (x_scores, y_scores) through mojolearn_member_call_named n_dst 2; one dst refused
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
#define P3XDEC_F MOJOLEARN_VALUE_FLOAT
#define P3XDEC_T MOJOLEARN_VALUE_TEXT
#define P3XDEC_B MOJOLEARN_VALUE_BOOL
#define P3XDEC_A MOJOLEARN_VALUE_ARRAY
#define P3XDEC_D MOJOLEARN_VALUE_DICT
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

/* a fit of the shared or the counts fixture, no y, with the fit's keywords (n_keywords 0: none) */
static int64_t p3xdec_fit_kw(int64_t family, int64_t state, const float *x, int64_t flags, int64_t n_keywords,
                             const char *const *keywords, const int64_t *kinds, const double *numbers,
                             const int64_t *integers, const char *const *texts, const double *const *tuples) {
    return mojolearn_member_fit(family, state, x, P3XDEC_ROWS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 0, flags, 0, NULL, 0, 0, 0,
                                n_keywords, keywords, kinds, numbers, integers, texts, tuples);
}

static int64_t p3xdec_fit(int64_t family, int64_t state, const float *x) {
    return p3xdec_fit_kw(family, state, x, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* an attribute read whole as float64 (malloc'ed; *count its elements); NULL when refused (the error is kept) */
static double *p3xdec_attr(const char *est, int64_t state, const char *name, int64_t *count) {
    int64_t r = 0, c = 0, t = -1;
    *count = 0;
    if (mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t) != 0) return NULL;
    int64_t n = r * c;
    double *v = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    OK(mojolearn_estimator_attribute(est, state, name, v, n * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &r, &c,
                                     &t));
    *count = n;
    return v;
}

static double p3xdec_scalar(const char *est, int64_t state, const char *name) {
    int64_t n = 0;
    double *v = p3xdec_attr(est, state, name, &n);
    CHECK(v != NULL && n == 1, "%s.%s: a scalar (%s)", est, name, v ? "" : last_error());
    double x = v ? v[0] : NAN;
    free(v);
    return x;
}

/* the float32 components_ of a fitted state (malloc'ed) */
static float *p3xdec_f32(const char *est, int64_t state, const char *name, int64_t *count) {
    int64_t r = 0, c = 0, t = -1;
    *count = 0;
    OK(mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t));
    float *v = (float *)calloc((size_t)(r * c > 0 ? r * c : 1), sizeof(float));
    OK(mojolearn_estimator_attribute(est, state, name, v, r * c * (int64_t)sizeof(float), MOJOLEARN_DTYPE_F32, &r, &c,
                                     &t));
    *count = r * c;
    return v;
}

/* fit_loop_ == (n_iter_ or `want_iterations`, milliseconds >= 0) after a fit */
static void p3xdec_fit_loop(const char *est, int64_t state, double want_iterations) {
    int64_t n = 0;
    double *loop = p3xdec_attr(est, state, "fit_loop_", &n);
    CHECK(loop != NULL && n == 2, "%s.fit_loop_ is a pair (%s)", est, loop ? "" : last_error());
    if (loop == NULL || n != 2) return;
    double iterations = want_iterations >= 0 ? want_iterations : p3xdec_scalar(est, state, "n_iter_");
    CHECK(loop[0] == iterations, "%s.fit_loop_[0] %g, iterations %g", est, loop[0], iterations);
    CHECK(loop[1] >= 0.0 && isfinite(loop[1]), "%s.fit_loop_[1] %g ms", est, loop[1]);
    free(loop);
}

static void smoke_p3xdec(void) {
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    const float *cx = MOJOLEARN_CONFORMANCE_COUNTS_X;
    int64_t family = -1, state = 0;

    /* ---- fit_loop_ x4 ---- */
    {
        const char *k[3] = {"n_components", "random_state", "max_iter"};
        int64_t kk[3] = {P3XDEC_I, P3XDEC_I, P3XDEC_I};
        double nn[3] = {2, 0, 50};
        OK(p3xdec_new("NMF", 3, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, cx));
        p3xdec_fit_loop("NMF", state, -1);
        OK(mojolearn_member_free(family, state));
    }
    {
        const char *k[2] = {"n_components", "random_state"};
        int64_t kk[2] = {P3XDEC_I, P3XDEC_I};
        double nn[2] = {2, 0};
        OK(p3xdec_new("FastICA", 2, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        p3xdec_fit_loop("FastICA", state, -1);
        OK(mojolearn_member_free(family, state));
    }
    {
        const char *k[1] = {"n_components"};
        int64_t kk[1] = {P3XDEC_I};
        double nn[1] = {1};
        OK(p3xdec_new("FactorAnalysis", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        p3xdec_fit_loop("FactorAnalysis", state, -1);
        /* loglike_: one log-likelihood per EM iteration (core/xdecomp_member.mojo FactorAnalysis scalars) */
        int64_t n = 0;
        double *ll = p3xdec_attr("FactorAnalysis", state, "loglike_", &n);
        CHECK(ll != NULL && (double)n == p3xdec_scalar("FactorAnalysis", state, "n_iter_"), "FactorAnalysis.loglike_");
        free(ll);
        /* get_covariance / get_precision: X-less TRANSFORM queries 1 and 2 (flags query + 1), d x d */
        float cov[P3XDEC_COLS * P3XDEC_COLS], prec[P3XDEC_COLS * P3XDEC_COLS];
        double unused = NAN;
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, cov, P3XDEC_COLS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                 1 + 1, &unused));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, prec, P3XDEC_COLS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                 2 + 1, &unused));
        for (int i = 0; i < P3XDEC_COLS; i++) {
            for (int j = 0; j < P3XDEC_COLS; j++) {
                CHECK(fabsf(cov[i * P3XDEC_COLS + j] - cov[j * P3XDEC_COLS + i]) <= 1e-5f * (1.0f + fabsf(cov[i * P3XDEC_COLS + j])),
                      "FactorAnalysis.get_covariance symmetric at %d,%d", i, j);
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
    {
        /* ALS: fit_loop_[0] is the `iterations` sweeps; training_loss_ with calculate_training_loss, one per sweep */
        const char *k[4] = {"factors", "iterations", "random_state", "calculate_training_loss"};
        int64_t kk[4] = {P3XDEC_I, P3XDEC_I, P3XDEC_I, P3XDEC_B};
        double nn[4] = {2, 3, 0, 1};
        OK(p3xdec_new("AlternatingLeastSquares", 4, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, cx));
        p3xdec_fit_loop("AlternatingLeastSquares", state, 3.0);
        int64_t n = 0;
        double *loss = p3xdec_attr("AlternatingLeastSquares", state, "training_loss_", &n);
        CHECK(loss != NULL && n == 3, "AlternatingLeastSquares.training_loss_ holds 3 losses (%lld)", (long long)n);
        for (int64_t i = 0; loss && i < n; i++) CHECK(isfinite(loss[i]), "training_loss_[%lld]", (long long)i);
        free(loss);
        /* similar_items(itemid=0, N=2) and recommend(userid=0, user_items=None, N=2): RESULT methods (PREDICT queries 2
         * and 1; lane AUDIT-P3-M-XDEC, were refused). The item itself is the most similar (cosine 1, ties to the lower
         * id: bindings/mojolearn/_decomp_als.py:154-170 "The item itself is included"); recommend's scores are ranked
         * (the dot products, highest first: :124-152); each returns min(N, n_items) ids */
        {
            const char *qk[2] = {"itemid", "N"};
            int64_t qkk[2] = {P3XDEC_I, P3XDEC_I};
            double qnn[2] = {0, 2};
            int64_t qii[2] = {0, 2};
            double unused = NAN;
            int64_t result = 0, r = 0, c = 0, t = -1;
            int32_t ids[16];
            float sc[16];
            OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                           0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, qk, qkk, qnn, qii,
                                           NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                           2 + 1, &unused, &result));
            CHECK(result != 0, "ALS.similar_items keeps a RESULT");
            OK(mojolearn_result_get(result, "ids", ids, (int64_t)sizeof ids, -1, &r, &c, &t));
            CHECK(r * (c > 0 ? c : 1) == 2 && ids[0] == 0, "ALS.similar_items(0, N=2): 2 ids, itself first (%d)",
                  (int)ids[0]);
            OK(mojolearn_result_get(result, "scores", sc, (int64_t)sizeof sc, -1, &r, &c, &t));
            CHECK(fabsf(sc[0] - 1.0f) < 1e-4f && sc[1] <= sc[0] + 1e-6f, "ALS.similar_items scores %g, %g", sc[0], sc[1]);
            OK(mojolearn_result_free(result));
            const char *rk[3] = {"userid", "user_items", "N"};
            int64_t rkk[3] = {P3XDEC_I, MOJOLEARN_VALUE_NONE, P3XDEC_I};
            double rnn[3] = {0, 0, 2};
            int64_t rii[3] = {0, 0, 2};
            result = 0;
            OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                           0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 3, rk, rkk, rnn, rii,
                                           NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                           1 + 1, &unused, &result));
            OK(mojolearn_result_get(result, "scores", sc, (int64_t)sizeof sc, -1, &r, &c, &t));
            CHECK(r * (c > 0 ? c : 1) == 2 && sc[0] >= sc[1], "ALS.recommend(0, None, N=2): ranked scores %g, %g", sc[0],
                  sc[1]);
            OK(mojolearn_result_free(result));
            /* N=-1: the door's words with the value (bindings/member_xdecomp_boundary_door.mojo:6102) */
            rnn[2] = -1;
            rii[2] = -1;
            result = 0;
            REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                                0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 3, rk, rkk, rnn,
                                                rii, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                                                NULL, 1 + 1, &unused, &result), "ALS.recommend N=-1");
            EXPECT_TEXT("recommend: N must be non-negative, got -1");
            /* an itemid past the items: the door's row check, before N (:6093-6098) */
            qnn[0] = 100000;
            qii[0] = 100000;
            result = 0;
            REFUSED(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                                0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, 2, qk, qkk, qnn,
                                                qii, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL,
                                                NULL, 2 + 1, &unused, &result), "ALS.similar_items itemid out of range");
            EXPECT_TEXT("x_decomp: matrix store does not match its shape");
        }
        OK(mojolearn_member_free(family, state));
        OK(p3xdec_new("AlternatingLeastSquares", 3, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, cx));
        CHECK(p3xdec_attr("AlternatingLeastSquares", state, "training_loss_", &n) == NULL, "training_loss_ refused");
        EXPECT_TEXT("AttributeError: 'AlternatingLeastSquares' object has no attribute 'training_loss_'");
        OK(mojolearn_member_free(family, state));
    }

    /* ---- LatentDirichletAllocation.partial_fit, perplexity, normalize ---- */
    {
        const char *k[3] = {"n_components", "random_state", "max_iter"};
        int64_t kk[3] = {P3XDEC_I, P3XDEC_I, P3XDEC_I};
        double nn[3] = {2, 0, 5};
        int64_t s1 = 0, s2 = 0;
        OK(p3xdec_new("LatentDirichletAllocation", 3, k, kk, nn, NULL, NULL, NULL, &family, &s1));
        OK(p3xdec_new("LatentDirichletAllocation", 3, k, kk, nn, NULL, NULL, NULL, &family, &s2));
        OK(p3xdec_fit_kw(family, s1, cx, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        double first = p3xdec_scalar("LatentDirichletAllocation", s1, "n_batch_iter_");
        OK(p3xdec_fit_kw(family, s1, cx, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        double second = p3xdec_scalar("LatentDirichletAllocation", s1, "n_batch_iter_");
        CHECK(second == first + 1.0, "LDA n_batch_iter_ %g then %g: one more per batch", first, second);
        OK(p3xdec_fit_kw(family, s2, cx, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(p3xdec_fit_kw(family, s2, cx, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        int64_t n1 = 0, n2 = 0;
        float *c1 = p3xdec_f32("LatentDirichletAllocation", s1, "components_", &n1);
        float *c2 = p3xdec_f32("LatentDirichletAllocation", s2, "components_", &n2);
        CHECK(n1 == n2 && n1 == 2 * P3XDEC_COLS && memcmp(c1, c2, (size_t)n1 * sizeof(float)) == 0,
              "LDA: two states fed the same batches hold the same components_");
        free(c1);
        free(c2);
        /* perplexity: SCORE query 1; sub_sampling=False given is the default's value */
        double p0 = NAN, p1 = NAN;
        OK(mojolearn_member_call(family, s1, MOJOLEARN_OP_SCORE, cx, P3XDEC_ROWS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 1 + 1, &p0));
        const char *sk[1] = {"sub_sampling"};
        int64_t skk[1] = {P3XDEC_B};
        double snn[1] = {0};
        int64_t result = 0;
        OK(mojolearn_member_call_named(family, s1, MOJOLEARN_OP_SCORE, cx, P3XDEC_ROWS, P3XDEC_COLS,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                       1, sk, skk, snn, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                       NULL, NULL, NULL, 1 + 1, &p1, &result));
        CHECK(isfinite(p0) && p0 > 0.0 && p0 == p1, "LDA perplexity %g / sub_sampling=False %g", p0, p1);
        /* transform: rows sum to 1 (normalize, the default); normalize=True given: the same bytes */
        float t0[P3XDEC_ROWS * 2], t1[P3XDEC_ROWS * 2];
        double unused = NAN;
        OK(mojolearn_member_call(family, s1, MOJOLEARN_OP_TRANSFORM, cx, P3XDEC_ROWS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, t0, P3XDEC_ROWS, 2, MOJOLEARN_DTYPE_F32, 0,
                                 &unused));
        const char *tk[1] = {"normalize"};
        void *dsts[1] = {t1};
        int64_t ranks[1] = {2};
        int64_t shape[2] = {P3XDEC_ROWS, 2};
        const int64_t *shapes[1] = {shape};
        int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
        double tnn[1] = {1};
        OK(mojolearn_member_call_named(family, s1, MOJOLEARN_OP_TRANSFORM, cx, P3XDEC_ROWS, P3XDEC_COLS,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32,
                                       1, tk, skk, tnn, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 1, dsts,
                                       ranks, shapes, dtypes, 0, &unused, &result));
        CHECK(memcmp(t0, t1, sizeof t0) == 0, "LDA transform normalize=True is the default's");
        for (int i = 0; i < P3XDEC_ROWS; i++)
            CHECK(fabs((double)t0[2 * i] + (double)t0[2 * i + 1] - 1.0) < 1e-5, "LDA transform row %d sums to 1", i);
        OK(mojolearn_member_free(family, s1));
        OK(mojolearn_member_free(family, s2));
        /* batch_size=0 with learning_method='batch': the fit does not read it, partial_fit refuses it */
        const char *bk[4] = {"n_components", "random_state", "max_iter", "batch_size"};
        int64_t bkk[4] = {P3XDEC_I, P3XDEC_I, P3XDEC_I, P3XDEC_I};
        double bnn[4] = {2, 0, 5, 0};
        OK(p3xdec_new("LatentDirichletAllocation", 4, bk, bkk, bnn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, cx));
        REFUSED(p3xdec_fit_kw(family, state, cx, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "LDA partial_fit batch_size=0");
        EXPECT_TEXT("batch_size must be a positive integer");
        OK(mojolearn_member_free(family, state));
        /* lane AUDIT-P3-M-XDEC (core/xdecomp_schema.mojo `lda_batch_size_hook`): batch_size=2.5, a float, the door's
         * `_batch_size` refuses (bindings/lda_native_door.mojo:134: not an int) only where it is read: a batch fit
         * accepts it, the partial_fit refuses it; an online fit refuses it */
        int64_t fkk[4] = {P3XDEC_I, P3XDEC_I, P3XDEC_I, P3XDEC_F};
        double fnn[4] = {2, 0, 5, 2.5};
        OK(p3xdec_new("LatentDirichletAllocation", 4, bk, fkk, fnn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, cx));
        REFUSED(p3xdec_fit_kw(family, state, cx, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL),
                "LDA partial_fit batch_size=2.5");
        EXPECT_TEXT("batch_size must be a positive integer");
        OK(mojolearn_member_free(family, state));
        const char *ok[5] = {"n_components", "random_state", "max_iter", "batch_size", "learning_method"};
        int64_t okk[5] = {P3XDEC_I, P3XDEC_I, P3XDEC_I, P3XDEC_F, P3XDEC_T};
        double onn[5] = {2, 0, 5, 2.5, 0};
        const char *ott[5] = {NULL, NULL, NULL, NULL, "online"};
        OK(p3xdec_new("LatentDirichletAllocation", 5, ok, okk, onn, NULL, ott, NULL, &family, &state));
        REFUSED(p3xdec_fit(family, state, cx), "LDA online fit batch_size=2.5");
        EXPECT_TEXT("batch_size must be a positive integer");
        OK(mojolearn_member_free(family, state));
        /* a fitted state's partial_fit continues it: n_batch_iter_ one more than the fit left */
        OK(p3xdec_new("LatentDirichletAllocation", 3, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, cx));
        double fitted_batches = p3xdec_scalar("LatentDirichletAllocation", state, "n_batch_iter_");
        OK(p3xdec_fit_kw(family, state, cx, MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        CHECK(p3xdec_scalar("LatentDirichletAllocation", state, "n_batch_iter_") == fitted_batches + 1.0,
              "LDA partial_fit after fit: n_batch_iter_ %g + 1", fitted_batches);
        OK(mojolearn_member_free(family, state));
    }

    /* ---- NMF init='custom': W and H as fit keywords ---- */
    {
        const char *k[4] = {"init", "random_state", "max_iter", "solver"};
        int64_t kk[4] = {P3XDEC_T, P3XDEC_I, P3XDEC_I, P3XDEC_T};
        double nn[4] = {0, 0, 20, 0};
        const char *tt[4] = {"custom", NULL, NULL, "mu"};
        double w[P3XDEC_ROWS * 2], h[2 * P3XDEC_COLS], h3[3 * P3XDEC_COLS];
        for (int i = 0; i < P3XDEC_ROWS * 2; i++) w[i] = 0.5 + 0.1 * (double)(i % 5);
        for (int i = 0; i < 2 * P3XDEC_COLS; i++) h[i] = 0.25 + 0.2 * (double)(i % 3);
        for (int i = 0; i < 3 * P3XDEC_COLS; i++) h3[i] = 0.3;
        const char *fk[2] = {"W", "H"};
        int64_t fkk[2] = {P3XDEC_A, P3XDEC_A};
        double fnn[2] = {2, P3XDEC_COLS};                            /* the columns of W and H */
        int64_t fii[2] = {P3XDEC_ROWS * 2, 2 * P3XDEC_COLS};         /* their element counts */
        const double *ftt[2] = {w, h};
        int64_t n1 = 0, n2 = 0;
        int64_t s1 = 0, s2 = 0;
        OK(p3xdec_new("NMF", 4, k, kk, nn, NULL, tt, NULL, &family, &s1));
        OK(p3xdec_fit_kw(family, s1, cx, 0, 2, fk, fkk, fnn, fii, NULL, ftt));
        CHECK(p3xdec_scalar("NMF", s1, "n_components_") == 2.0, "NMF custom: n_components_ is H's rows");
        OK(p3xdec_new("NMF", 4, k, kk, nn, NULL, tt, NULL, &family, &s2));
        OK(p3xdec_fit_kw(family, s2, cx, 0, 2, fk, fkk, fnn, fii, NULL, ftt));
        float *c1 = p3xdec_f32("NMF", s1, "components_", &n1);
        float *c2 = p3xdec_f32("NMF", s2, "components_", &n2);
        CHECK(n1 == n2 && n1 == 2 * P3XDEC_COLS && memcmp(c1, c2, (size_t)n1 * sizeof(float)) == 0,
              "NMF custom: two fits from the same W and H hold the same components_");
        free(c1);
        free(c2);
        /* a custom fit without W and H (core/xdecomp_member.mojo `_fit_nmf_rows`) */
        /* the Python door's text: its admission of W=None (bindings/sequential_inputs_door.mojo:170; lane
         * AUDIT-P3-M-XDEC, was a text of ours) */
        REFUSED(p3xdec_fit(family, s2, cx), "NMF custom without W and H");
        EXPECT_TEXT("TypeError: inputs must contain numeric scalars");
        /* H alone (W None): refused in the same words, W being admitted first */
        const char *hk[1] = {"H"};
        int64_t hkk[1] = {P3XDEC_A};
        double hnn[1] = {P3XDEC_COLS};
        int64_t hii[1] = {2 * P3XDEC_COLS};
        const double *htt[1] = {h};
        REFUSED(p3xdec_fit_kw(family, s2, cx, 0, 1, hk, hkk, hnn, hii, NULL, htt), "NMF custom H alone");
        EXPECT_TEXT("TypeError: inputs must contain numeric scalars");
        /* W (12 x 2) with H (3 x 3): the door's custom shape check (x_decomp/nmf_native_run.mojo:86) */
        int64_t bii[2] = {P3XDEC_ROWS * 2, 3 * P3XDEC_COLS};
        const double *btt[2] = {w, h3};
        REFUSED(p3xdec_fit_kw(family, s2, cx, 0, 2, fk, fkk, fnn, bii, NULL, btt), "NMF custom shapes");
        EXPECT_TEXT("NMF: W must be (n_samples, n_components) and H (n_components, n_features) for init='custom'");
        OK(mojolearn_member_free(family, s1));
        OK(mojolearn_member_free(family, s2));
        /* n_components='abc' with init='custom': the Python door's custom branch never reads it (lane AUDIT-P3-M-XDEC,
         * bindings/member_xdecomp_boundary_door.mojo:3278-3286), so the fit runs; n_components_ is H's rows */
        const char *ck[5] = {"init", "random_state", "max_iter", "solver", "n_components"};
        int64_t ckk[5] = {P3XDEC_T, P3XDEC_I, P3XDEC_I, P3XDEC_T, P3XDEC_T};
        double cnn[5] = {0, 0, 20, 0, 0};
        const char *ctt[5] = {"custom", NULL, NULL, "mu", "abc"};
        OK(p3xdec_new("NMF", 5, ck, ckk, cnn, NULL, ctt, NULL, &family, &state));
        OK(p3xdec_fit_kw(family, state, cx, 0, 2, fk, fkk, fnn, fii, NULL, ftt));
        CHECK(p3xdec_scalar("NMF", state, "n_components_") == 2.0, "NMF custom n_components='abc': H's rows");
        OK(mojolearn_member_free(family, state));
    }

    /* ---- FastICA fun_args ---- */
    {
        const char *k[3] = {"n_components", "random_state", "fun_args"};
        int64_t kk[3] = {P3XDEC_I, P3XDEC_I, P3XDEC_D};
        double nn[3] = {2, 0, 0};
        int64_t ii[3] = {2, 0, 1};  /* the two ints exactly (integers given: an INT is read from it), the dict's 1 entry */
        const char *tt[3] = {NULL, NULL, "alpha"};
        double one[1] = {1.0}, three[1] = {3.0};
        const double *t1[3] = {NULL, NULL, one};
        const double *t3[3] = {NULL, NULL, three};
        int64_t s0 = 0, s1 = 0, n0 = 0, n1 = 0;
        OK(p3xdec_new("FastICA", 2, k, kk, nn, NULL, NULL, NULL, &family, &s0));
        OK(p3xdec_fit(family, s0, fx));
        OK(p3xdec_new("FastICA", 3, k, kk, nn, ii, tt, t1, &family, &s1));
        OK(p3xdec_fit(family, s1, fx));
        float *c0 = p3xdec_f32("FastICA", s0, "components_", &n0);
        float *c1 = p3xdec_f32("FastICA", s1, "components_", &n1);
        CHECK(n0 == n1 && memcmp(c0, c1, (size_t)n0 * sizeof(float)) == 0,
              "FastICA fun_args={'alpha': 1.0} is the default's fit");
        free(c0);
        free(c1);
        OK(mojolearn_member_free(family, s0));
        OK(mojolearn_member_free(family, s1));
        /* {'alpha': 3.0}: refused at the fit (stage fit_data) in the door's words */
        OK(p3xdec_new("FastICA", 3, k, kk, nn, ii, tt, t3, &family, &state));
        REFUSED(p3xdec_fit(family, state, fx), "FastICA alpha 3");
        EXPECT_TEXT("alpha must be in [1,2]");
        OK(mojolearn_member_free(family, state));
        /* fun_args=5: a truthy non-dict fails `.get` */
        int64_t ik[3] = {P3XDEC_I, P3XDEC_I, P3XDEC_I};
        double inn[3] = {2, 0, 5};
        OK(p3xdec_new("FastICA", 3, k, ik, inn, NULL, NULL, NULL, &family, &state));
        REFUSED(p3xdec_fit(family, state, fx), "FastICA fun_args=5");
        EXPECT_TEXT("AttributeError: 'int' object has no attribute 'get'");
        OK(mojolearn_member_free(family, state));
        /* fun_args a one-element array [1.0] (truthy, no `.get`): NumPy's qualified type in the AttributeError (lane
         * AUDIT-P3-M-XDEC) */
        int64_t ak[3] = {P3XDEC_I, P3XDEC_I, P3XDEC_A};
        double ann[3] = {2, 0, 1};      /* the array's one column */
        int64_t aii[3] = {2, 0, 1};     /* its one element */
        const double *att[3] = {NULL, NULL, one};
        OK(p3xdec_new("FastICA", 3, k, ak, ann, aii, NULL, att, &family, &state));
        REFUSED(p3xdec_fit(family, state, fx), "FastICA fun_args=array([1.0])");
        EXPECT_TEXT("AttributeError: 'numpy.ndarray' object has no attribute 'get'");
        OK(mojolearn_member_free(family, state));
        /* fun='exp': fun_args is not read (read_when fun 'logcosh') */
        const char *ek[4] = {"n_components", "random_state", "fun_args", "fun"};
        int64_t ekk[4] = {P3XDEC_I, P3XDEC_I, P3XDEC_D, P3XDEC_T};
        double enn[4] = {2, 0, 0, 0};
        int64_t eii[4] = {2, 0, 1, 0};
        const char *ett[4] = {NULL, NULL, "alpha", "exp"};
        const double *etu[4] = {NULL, NULL, three, NULL};
        OK(p3xdec_new("FastICA", 4, ek, ekk, enn, eii, ett, etu, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        OK(mojolearn_member_free(family, state));
    }

    /* ---- random projections without compute_inverse_components ---- */
    {
        const char *k[2] = {"n_components", "random_state"};
        int64_t kk[2] = {P3XDEC_I, P3XDEC_I};
        double nn[2] = {2, 5};
        OK(p3xdec_new("GaussianRandomProjection", 2, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        float t[P3XDEC_ROWS * 2], back[P3XDEC_ROWS * P3XDEC_COLS];
        double unused = NAN;
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, fx, P3XDEC_ROWS, P3XDEC_COLS,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, t, P3XDEC_ROWS, 2,
                                 MOJOLEARN_DTYPE_F32, 0, &unused));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, t, P3XDEC_ROWS, 2, MOJOLEARN_DTYPE_F32,
                                 NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, back, P3XDEC_ROWS, P3XDEC_COLS,
                                 MOJOLEARN_DTYPE_F32, 0, &unused));
        for (int i = 0; i < P3XDEC_ROWS * P3XDEC_COLS; i++) CHECK(isfinite(back[i]), "GRP inverse_transform finite");
        int64_t n = 0;
        CHECK(p3xdec_attr("GaussianRandomProjection", state, "inverse_components_", &n) == NULL,
              "inverse_components_ refused without compute_inverse_components");
        EXPECT_TEXT("AttributeError: 'GaussianRandomProjection' object has no attribute 'inverse_components_'");
        /* lane SFIX-RESTORE: the count, and the core's words only when the call was refused (last_error() kept the
           inverse_components_ refusal above, which this check printed as its own) */
        int64_t grp_names = smoke_names_call("GaussianRandomProjection", family, state, 2);
        CHECK(grp_names == 2, "GaussianRandomProjection.get_feature_names_out: %lld names%s%s", (long long)grp_names,
              grp_names < 0 ? ": " : "", grp_names < 0 ? last_error() : "");
        OK(mojolearn_member_free(family, state));
    }

    /* ---- MinCovDet get_precision and mahalanobis ---- */
    {
        const char *k[1] = {"random_state"};
        int64_t kk[1] = {P3XDEC_I};
        double nn[1] = {3};
        OK(p3xdec_new("MinCovDet", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        float prec[P3XDEC_COLS * P3XDEC_COLS], dist[P3XDEC_ROWS];
        double unused = NAN;
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_TRANSFORM, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, prec, P3XDEC_COLS, P3XDEC_COLS, MOJOLEARN_DTYPE_F32,
                                 1 + 1, &unused));
        int64_t n = 0;
        float *kept = p3xdec_f32("MinCovDet", state, "precision_", &n);
        CHECK(n == P3XDEC_COLS * P3XDEC_COLS && memcmp(kept, prec, sizeof prec) == 0,
              "MinCovDet.get_precision() == precision_");
        free(kept);
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE_SAMPLES, fx, P3XDEC_ROWS, P3XDEC_COLS,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, dist, P3XDEC_ROWS, 1,
                                 MOJOLEARN_DTYPE_F32, 2 + 1, &unused));
        float *fitted = p3xdec_f32("MinCovDet", state, "dist_", &n);
        for (int i = 0; i < P3XDEC_ROWS && n == P3XDEC_ROWS; i++)
            CHECK(fabsf(dist[i] - fitted[i]) <= 1e-4f * (1.0f + fabsf(fitted[i])),
                  "MinCovDet.mahalanobis(X)[%d] %g, dist_ %g", i, dist[i], fitted[i]);
        free(fitted);
        OK(mojolearn_member_free(family, state));
    }

    /* ---- Isomap reconstruction_error, MDS n_iter_ and fit(init=...) ---- */
    {
        const char *k[2] = {"n_neighbors", "n_components"};
        int64_t kk[2] = {P3XDEC_I, P3XDEC_I};
        double nn[2] = {8, 2};
        OK(p3xdec_new("Isomap", 2, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        double error = NAN;
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                 MOJOLEARN_DTYPE_F32, NULL, 0, 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 1 + 1, &error));
        CHECK(isfinite(error) && error >= 0.0, "Isomap.reconstruction_error() %g", error);
        OK(mojolearn_member_free(family, state));
    }
    {
        const char *k[4] = {"n_components", "n_init", "max_iter", "random_state"};
        int64_t kk[4] = {P3XDEC_I, P3XDEC_I, P3XDEC_I, P3XDEC_I};
        double nn[4] = {2, 1, 50, 0};
        OK(p3xdec_new("MDS", 4, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        CHECK(p3xdec_scalar("MDS", state, "n_iter_") >= 1.0, "MDS.n_iter_");
        double start[P3XDEC_ROWS * 2];
        for (int i = 0; i < P3XDEC_ROWS * 2; i++) start[i] = (double)(i % 7) * 0.1 - 0.3;
        const char *fk[1] = {"init"};
        int64_t fkk[1] = {P3XDEC_A};
        double fnn[1] = {2};
        int64_t fii[1] = {P3XDEC_ROWS * 2};
        const double *ftt[1] = {start};
        OK(p3xdec_fit_kw(family, state, fx, 0, 1, fk, fkk, fnn, fii, NULL, ftt));
        CHECK(p3xdec_scalar("MDS", state, "n_iter_") >= 1.0, "MDS fit(init=array).n_iter_");
        OK(mojolearn_member_free(family, state));
    }

    /* ---- refused in words: DECOMPOSITION and PLS ---- */
    {
        const char *k[1] = {"n_components"};
        int64_t kk[1] = {P3XDEC_I};
        double nn[1] = {2};
        OK(p3xdec_new("PCA", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(p3xdec_fit(family, state, fx));
        /* input_copied_ is served since M-XDEC G3 / M-NB SN4 (core/member_schema_run.mojo SCHEMA_ATTR_FIT_COPIED): a
         * BYTE attribute (MOJOLEARN_DTYPE_U8) read AS STORED only (capi/mojolearn_core.h mojolearn_estimator_attribute),
         * 0 here: a float32 row-major X is not cast */
        uint8_t copied = 2;
        int64_t r = 0, c = 0, t = -1;
        OK(mojolearn_estimator_attribute("PCA", state, "input_copied_", &copied, (int64_t)sizeof copied, -1, &r, &c,
                                         &t));
        CHECK(r * c == 1 && t == MOJOLEARN_DTYPE_U8 && copied == 0, "PCA.input_copied_ %lld x %lld dtype %lld = %d, "
              "want one byte 0", (long long)r, (long long)c, (long long)t, (int)copied);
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
