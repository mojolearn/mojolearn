/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lack_b.h: WHAT LANE LACK-B ADDED TO SERVED ESTIMATORS, FROM PLAIN C (lane lack-b, 2026-12-07). Included by
 * capi_smoke.c (part `lack_b`, wired by the WIRE lane); uses its CHECK / OK / REFUSED / last_error. Every expectation
 * comes from the old Python package's rule (file:line beside it) or from a property of the fixture, never from this
 * library's output:
 *
 *   one_to_one   StandardScaler fitted on 4 x 3: get_feature_names_out answers x0, x1, x2 (scikit-learn's
 *                OneToOneFeatureMixin, bindings/feature_names_pack.mojo :630-632 and `_input_names` :331-339);
 *                input_features "a\x1fb\x1fc" answers a, b, c (the given names, :310-327); two names are refused
 *                "ValueError: input_features should have length equal to number of features (3), got 2" (:324-326);
 *                an unfitted state is refused with NotFittedError (`_fitted`). The same for Binarizer (the
 *                stateless PREP rule, bindings/mojolearn/_prep_stateless.py:461).
 *   spline       SplineTransformer() (n_knots 5, degree 3: n_knots + degree - 1 = 7 splines per feature, scikit-learn's
 *                n_features_out_) on 6 x 2: 14 names, x0_sp_0 first and x1_sp_0 the eighth (`_spline` :451-463)
 *   isotonic     IsotonicRegression on 5 x 1: one name, isotonicregression0 (_linear_isotonic.py:129, AXIS_ONE)
 *   kpca         KernelPCA(n_components=2) on 6 x 2: kernelpca0, kernelpca1 (`_kpca_names` over eigenvalues_)
 *   nc_log       NearestCentroid on two separated groups: predict_log_proba is the log of predict_proba
 *                (_neighbors_nearest_centroid.py:172-186: the log-softmax of the decision), float32 tolerance
 *   tree_score   DecisionTreeClassifier on separable 6 x 1 data: score(X, y') with y' the labels with row 0 flipped
 *                and weights 3, 1, 1, 1, 1, 1 is (8 - 3) / 8 = 0.625 (scikit-learn's weighted accuracy,
 *                _forest_protocol.py:174); without weights 5 / 6
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_LACK_B_H
#define MOJOLEARN_SMOKE_LACK_B_H

#include <math.h>
#include <string.h>

/* get_feature_names_out of a fitted state; input_features (NULL: none) as one TEXT value joined by "\x1f". Writes at
 * most cap bytes of the NUL-ended names into text; returns the name count, or -1 when the call refused. */
static int64_t lackb_names(int64_t family, int64_t state, const char *input_features, char *text, int64_t cap) {
    int64_t result = 0;
    double unused = NAN;
    const char *keys[1] = {"input_features"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    double numbers[1] = {0.0};
    const char *texts[1] = {input_features};
    int64_t n = input_features ? 1 : 0;
    int64_t rc = mojolearn_member_call_named(family, state, MOJOLEARN_OP_NAMES, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL,
                                             0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, n, n ? keys : NULL,
                                             n ? kinds : NULL, n ? numbers : NULL, NULL, n ? texts : NULL, NULL, NULL,
                                             0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, &unused,
                                             &result);
    if (rc != 0) return -1;
    int64_t rows = -1, bytes = -1, dtype = -1;
    OK(mojolearn_result_get(result, "names", NULL, 0, -1, &rows, &bytes, &dtype));
    CHECK(dtype == MOJOLEARN_DTYPE_TEXT, "get_feature_names_out: names dtype %lld, not TEXT", (long long)dtype);
    memset(text, 0, (size_t)cap);
    if (bytes > 0 && bytes <= cap) OK(mojolearn_result_get(result, "names", text, bytes, -1, &rows, &bytes, &dtype));
    CHECK(bytes <= cap, "get_feature_names_out: %lld bytes of names, more than this test's %lld", (long long)bytes,
          (long long)cap);
    OK(mojolearn_result_free(result));
    return rows;
}

/* the k-th NUL-ended name of text (k from 0) */
static const char *lackb_name_at(const char *text, int64_t k) {
    const char *at = text;
    for (int64_t i = 0; i < k; i++) at += strlen(at) + 1;
    return at;
}

static void lackb_fit_x(int64_t family, int64_t state, const float *x, int64_t n, int64_t d, const void *y,
                        int64_t y_dtype) {
    /* y as the caller holds it (MOJOLEARN_CLASSES_GIVEN, ABI 14: routed by the fit's schema, Python's fit(X, y)):
       classes 0 means targets, which a classifier's int32 / float32 labels are not (rt-classical) */
    OK(mojolearn_member_fit(family, state, x, n, d, MOJOLEARN_DTYPE_F32, y, y ? n : 0, y ? 1 : 0, y_dtype, NULL, 0,
                            MOJOLEARN_DTYPE_F32, y ? MOJOLEARN_CLASSES_GIVEN : 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL,
                            NULL, NULL, NULL, NULL));
}

static const float LACKB_X43[12] = {1, 2, 3, 4, 0, 6, 7, 8, 1, 2, 5, 9};

static void lackb_one_to_one(const char *estimator) {
    int64_t family = -1, state = 0;
    char text[256];
    OK(mojolearn_estimator_new_named(estimator, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    CHECK(lackb_names(family, state, NULL, text, (int64_t)sizeof text) == -1 &&
              strstr(last_error(), "NotFittedError") != NULL,
          "%s.get_feature_names_out before a fit: %s, want NotFittedError", estimator, last_error());
    lackb_fit_x(family, state, LACKB_X43, 4, 3, NULL, MOJOLEARN_DTYPE_F32);
    int64_t count = lackb_names(family, state, NULL, text, (int64_t)sizeof text);
    CHECK(count == 3 && !strcmp(lackb_name_at(text, 0), "x0") && !strcmp(lackb_name_at(text, 1), "x1") &&
              !strcmp(lackb_name_at(text, 2), "x2"),
          "%s.get_feature_names_out: %lld names (%s), want x0 x1 x2", estimator, (long long)count, last_error());
    count = lackb_names(family, state, "a\x1f" "b\x1f" "c", text, (int64_t)sizeof text);
    CHECK(count == 3 && !strcmp(lackb_name_at(text, 0), "a") && !strcmp(lackb_name_at(text, 1), "b") &&
              !strcmp(lackb_name_at(text, 2), "c"),
          "%s.get_feature_names_out(input_features=a,b,c): %lld names, want a b c", estimator, (long long)count);
    CHECK(lackb_names(family, state, "a\x1f" "b", text, (int64_t)sizeof text) == -1 &&
              strstr(last_error(), "input_features should have length equal to number of features (3), got 2") !=
                  NULL,
          "%s.get_feature_names_out(two names): %s", estimator, last_error());
    OK(mojolearn_member_free(family, state));
}

static void lackb_spline(void) {
#ifdef MOJOLEARN_EST_SPLINETRANSFORMER
    static const float x[12] = {0, 5, 1, 4, 2, 3, 3, 2, 4, 1, 5, 0};
    int64_t family = -1, state = 0;
    char text[512];
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_SPLINETRANSFORMER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    lackb_fit_x(family, state, x, 6, 2, NULL, MOJOLEARN_DTYPE_F32);
    int64_t count = lackb_names(family, state, NULL, text, (int64_t)sizeof text);
    CHECK(count == 14 && !strcmp(lackb_name_at(text, 0), "x0_sp_0") && !strcmp(lackb_name_at(text, 6), "x0_sp_6") &&
              !strcmp(lackb_name_at(text, 7), "x1_sp_0"),
          "SplineTransformer.get_feature_names_out: %lld names (%s), want 14 from x0_sp_0, x1_sp_0 the eighth",
          (long long)count, last_error());
    OK(mojolearn_member_free(family, state));
#endif
}

static void lackb_prefixed(const char *estimator, const float *x, int64_t n, int64_t d, const float *y,
                           int64_t n_keys, const char *const *keys, const int64_t *kinds, const double *numbers,
                           const char *first, int64_t want) {
    int64_t family = -1, state = 0;
    char text[256];
    OK(mojolearn_estimator_new_named(estimator, n_keys, keys, kinds, numbers, NULL, NULL, NULL, &family, &state));
    lackb_fit_x(family, state, x, n, d, y, MOJOLEARN_DTYPE_F32);
    int64_t count = lackb_names(family, state, NULL, text, (int64_t)sizeof text);
    CHECK(count == want && !strcmp(lackb_name_at(text, 0), first),
          "%s.get_feature_names_out: %lld names (%s), want %lld from %s", estimator, (long long)count, last_error(),
          (long long)want, first);
    OK(mojolearn_member_free(family, state));
}

static void lackb_nc_log(void) {
#ifdef MOJOLEARN_EST_NEARESTCENTROID
    static const float x[16] = {0, 0, 1, 0, 0, 1, 1, 1, 10, 10, 11, 10, 10, 11, 11, 11};
    static const int32_t y[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    static const float q[6] = {0.5f, 0.5f, 10.5f, 10.5f, 5.0f, 6.0f};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_NEARESTCENTROID, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    lackb_fit_x(family, state, x, 8, 2, y, MOJOLEARN_DTYPE_I32);
    float proba[6], logp[6];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, q, 3, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, proba, 3, 2, MOJOLEARN_DTYPE_F32, 0, NULL));
    int64_t query = -1;
    OK(mojolearn_estimator_method(MOJOLEARN_EST_NEARESTCENTROID, "predict_log_proba", 0, NULL, 0, NULL, NULL, NULL,
                                  NULL, NULL, NULL, NULL, &query));
    CHECK(query == 104, "NearestCentroid.predict_log_proba's query %lld, want 104 (NC_PROBA_LOG)", (long long)query);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, q, 3, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0,
                             NULL, 0, MOJOLEARN_DTYPE_F32, logp, 3, 2, MOJOLEARN_DTYPE_F32, query + 1, NULL));
    for (int i = 0; i < 6; i++)
        CHECK(proba[i] <= 0.0f || fabsf(logp[i] - logf(proba[i])) <= 1e-4f * (1.0f + fabsf(logp[i])),
              "NearestCentroid.predict_log_proba[%d] %g, log(predict_proba) %g", i, (double)logp[i],
              (double)logf(proba[i]));
    OK(mojolearn_member_free(family, state));
#endif
}

static void lackb_tree_score(void) {
#ifdef MOJOLEARN_EST_DECISIONTREECLASSIFIER
    static const float x[6] = {0, 1, 2, 10, 11, 12};
    static const int32_t y[6] = {0, 0, 0, 1, 1, 1};
    static const int32_t flipped[6] = {1, 0, 0, 1, 1, 1};
    static const float w[6] = {3, 1, 1, 1, 1, 1};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_DECISIONTREECLASSIFIER, 0, NULL, NULL, NULL, NULL, NULL, NULL,
                                     &family, &state));
    lackb_fit_x(family, state, x, 6, 1, y, MOJOLEARN_DTYPE_I32);
    double plain = -1.0, weighted = -1.0;
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, x, 6, 1, MOJOLEARN_DTYPE_F32, flipped, 6, 1,
                             MOJOLEARN_DTYPE_I32, NULL, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0,
                             &plain));
    CHECK(fabs(plain - 5.0 / 6.0) <= 1e-12, "DecisionTreeClassifier.score %g, want 5/6", plain);
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_SCORE, x, 6, 1, MOJOLEARN_DTYPE_F32, flipped, 6, 1,
                             MOJOLEARN_DTYPE_I32, w, 6, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F64, 0,
                             &weighted));
    CHECK(fabs(weighted - 0.625) <= 1e-12, "DecisionTreeClassifier.score(sample_weight) %g, want 5/8", weighted);
    OK(mojolearn_member_free(family, state));
#endif
}

static void smoke_lack_b(void) {
#ifdef MOJOLEARN_EST_STANDARDSCALER
    lackb_one_to_one(MOJOLEARN_EST_STANDARDSCALER);
#endif
#ifdef MOJOLEARN_EST_BINARIZER
    lackb_one_to_one(MOJOLEARN_EST_BINARIZER);
#endif
    lackb_spline();
#ifdef MOJOLEARN_EST_ISOTONICREGRESSION
    {
        static const float x[5] = {1, 2, 3, 4, 5};
        static const float y[5] = {1, 3, 2, 4, 5};
        lackb_prefixed(MOJOLEARN_EST_ISOTONICREGRESSION, x, 5, 1, y, 0, NULL, NULL, NULL, "isotonicregression0", 1);
    }
#endif
#ifdef MOJOLEARN_EST_KERNELPCA
    {
        static const float x[12] = {0, 1, 1, 0, 2, 3, 3, 2, 4, 6, 6, 4};
        const char *keys[1] = {"n_components"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {2.0};
        lackb_prefixed(MOJOLEARN_EST_KERNELPCA, x, 6, 2, NULL, 1, keys, kinds, numbers, "kernelpca0", 2);
    }
#endif
    lackb_nc_log();
    lackb_tree_score();
}

#endif
