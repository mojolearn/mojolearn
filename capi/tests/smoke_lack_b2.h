/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lack_b2.h: WHAT LANE LACK-B2 ADDED TO SERVED ESTIMATORS, FROM PLAIN C (lane lack-b2, 2026-12-07). Included by
 * capi_smoke.c after smoke_lack_b.h (part `lack_b2`, wired by the WIRE lane); uses its CHECK / OK / last_error and
 * smoke_lack_b.h's lackb_names / lackb_name_at / lackb_fit_x. Every expectation comes from the old Python package's
 * rule (file:line beside it) or from a property of the fixture, never from this library's output:
 *
 *   poly         PolynomialFeatures() (degree 2, include_bias) on 3 x 2: names 1, x0, x1, x0^2, x0 x1, x1^2
 *                (bindings/feature_names_pack.mojo `_polynomial` over scikit-learn's term order) and powers_ the
 *                6 x 2 int64 exponents [[0,0],[1,0],[0,1],[2,0],[1,1],[0,2]] (x_prep `_poly_powers`)
 *   support      VarianceThreshold() on 4 x 3 whose middle column is constant: get_support() the mask 1, 0, 1 (bytes),
 *                get_support(indices=True) the int64 indices 0, 2, get_feature_names_out x0, x2 (SelectorMixin)
 *   bayes        BayesianRidge on 6 x 2: X_scale_ is two ones (the old PACK's ones), sigma_ is 2 x 2 and symmetric
 *                (V diag(.) V'), predict_std's std output nonnegative
 *   mlb          MultiLabelBinarizer fitted on the ragged labels {1, 2}, {3}, {} (X the counts 2, 1, 0; y 1, 2, 3):
 *                inverse_transform of [[1,0,1],[0,1,0]] answers the codes 0, 2 | 1 with counts 2, 1
 *                (`_mlb_inverse`: the set columns of each row, in order)
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_LACK_B2_H
#define MOJOLEARN_SMOKE_LACK_B2_H

#include <math.h>
#include <string.h>

/* A RESULT method of `state` (X-less unless x is given), its keywords (one INT / BOOL at most); returns the result
 * handle, or -1 when the call refused. */
static int64_t lackb2_result(int64_t family, int64_t state, int64_t op, int64_t query, const float *x, int64_t n,
                             int64_t d, const char *key, double number, int64_t kind) {
    int64_t result = 0;
    double unused = NAN;
    const char *keys[1] = {key};
    int64_t kinds[1] = {kind};
    double numbers[1] = {number};
    int64_t k = key ? 1 : 0;
    int64_t rc = mojolearn_member_call_named(family, state, op, x, x ? n : 0, x ? d : 0, MOJOLEARN_DTYPE_F32, NULL, 0,
                                             0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, k, k ? keys : NULL, k ? kinds : NULL,
                                             k ? numbers : NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                             NULL, 0, NULL, NULL, NULL, NULL, query + 1, &unused, &result);
    return rc == 0 ? result : -1;
}

static int64_t lackb2_query(const char *estimator, const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method(estimator, method, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    return query;
}

static void lackb2_poly(void) {
#ifdef MOJOLEARN_EST_POLYNOMIALFEATURES
    static const float x[6] = {1, 2, 3, 4, 5, 6};
    static const char *want[6] = {"1", "x0", "x1", "x0^2", "x0 x1", "x1^2"};
    static const int64_t powers[12] = {0, 0, 1, 0, 0, 1, 2, 0, 1, 1, 0, 2};
    int64_t family = -1, state = 0;
    char text[256];
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_POLYNOMIALFEATURES, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    lackb_fit_x(family, state, x, 3, 2, NULL, 0);
    int64_t count = lackb_names(family, state, NULL, text, (int64_t)sizeof text);
    CHECK(count == 6, "PolynomialFeatures.get_feature_names_out: %lld names (%s), want 6", (long long)count,
          last_error());
    for (int64_t i = 0; i < 6 && count == 6; i++)
        CHECK(!strcmp(lackb_name_at(text, i), want[i]), "PolynomialFeatures name %lld: %s, want %s", (long long)i,
              lackb_name_at(text, i), want[i]);
    int64_t got[12], r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_POLYNOMIALFEATURES, state, "powers_", got, (int64_t)sizeof got,
                                     MOJOLEARN_DTYPE_I64, &r, &c, &t));
    CHECK(r == 6 && c == 2, "PolynomialFeatures.powers_ is %lld x %lld, want 6 x 2", (long long)r, (long long)c);
    for (int i = 0; i < 12; i++)
        CHECK(got[i] == powers[i], "PolynomialFeatures.powers_[%d] %lld, want %lld", i, (long long)got[i],
              (long long)powers[i]);
    OK(mojolearn_member_free(family, state));
#endif
}

static void lackb2_support(void) {
#ifdef MOJOLEARN_EST_VARIANCETHRESHOLD
    static const float x[12] = {1, 5, 0, 2, 5, 1, 3, 5, 0, 4, 5, 1};
    int64_t family = -1, state = 0;
    char text[64];
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_VARIANCETHRESHOLD, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    lackb_fit_x(family, state, x, 4, 3, NULL, 0);
    int64_t query = lackb2_query(MOJOLEARN_EST_VARIANCETHRESHOLD, "get_support");
    int64_t result = lackb2_result(family, state, MOJOLEARN_OP_PREDICT, query, NULL, 0, 0, NULL, 0.0, 0);
    CHECK(result > 0, "VarianceThreshold.get_support refused: %s", last_error());
    if (result > 0) {
        uint8_t mask[3] = {9, 9, 9};
        int64_t rows = -1, bytes = -1, dtype = -1;
        OK(mojolearn_result_get(result, "support", mask, 3, -1, &rows, &bytes, &dtype));
        CHECK(mask[0] == 1 && mask[1] == 0 && mask[2] == 1, "VarianceThreshold.get_support %d %d %d, want 1 0 1",
              mask[0], mask[1], mask[2]);
        OK(mojolearn_result_free(result));
    }
    result = lackb2_result(family, state, MOJOLEARN_OP_PREDICT, query, NULL, 0, 0, "indices", 1.0,
                           MOJOLEARN_VALUE_BOOL);
    CHECK(result > 0, "VarianceThreshold.get_support(indices=True) refused: %s", last_error());
    if (result > 0) {
        int64_t ids[2] = {-1, -1};
        int64_t rows = -1, bytes = -1, dtype = -1;
        OK(mojolearn_result_get(result, "support", ids, (int64_t)sizeof ids, -1, &rows, &bytes, &dtype));
        CHECK(dtype == MOJOLEARN_DTYPE_I64 && ids[0] == 0 && ids[1] == 2,
              "VarianceThreshold.get_support(indices=True) %lld %lld (dtype %lld), want 0 2 int64", (long long)ids[0],
              (long long)ids[1], (long long)dtype);
        OK(mojolearn_result_free(result));
    }
    int64_t count = lackb_names(family, state, NULL, text, (int64_t)sizeof text);
    CHECK(count == 2 && !strcmp(lackb_name_at(text, 0), "x0") && !strcmp(lackb_name_at(text, 1), "x2"),
          "VarianceThreshold.get_feature_names_out: %lld names, want x0, x2 (%s)", (long long)count, last_error());
    OK(mojolearn_member_free(family, state));
#endif
}

static void lackb2_bayes(void) {
#ifdef MOJOLEARN_EST_BAYESIANRIDGE
    static const float x[12] = {0, 1, 1, 0, 2, 1, 1, 2, 3, 1, 2, 3};
    static const float y[6] = {1, 1, 3, 3, 4, 5};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_BAYESIANRIDGE, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    lackb_fit_x(family, state, x, 6, 2, y, MOJOLEARN_DTYPE_F32);
    float scale[2] = {0, 0}, sigma[4] = {0, 0, 0, 0};
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_BAYESIANRIDGE, state, "X_scale_", scale, (int64_t)sizeof scale,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(scale[0] == 1.0f && scale[1] == 1.0f, "BayesianRidge.X_scale_ %g %g, want ones", (double)scale[0],
          (double)scale[1]);
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_BAYESIANRIDGE, state, "sigma_", sigma, (int64_t)sizeof sigma,
                                     MOJOLEARN_DTYPE_F32, &r, &c, &t));
    CHECK(r * c == 4 && fabsf(sigma[1] - sigma[2]) <= 1e-6f * (1.0f + fabsf(sigma[1])) && sigma[0] > 0 && sigma[3] > 0,
          "BayesianRidge.sigma_ %g %g %g %g: not a 2 x 2 covariance", (double)sigma[0], (double)sigma[1],
          (double)sigma[2], (double)sigma[3]);
    float std[6];
    OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_STD, x, 6, 2, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL,
                             0, MOJOLEARN_DTYPE_F32, std, 6, 1, MOJOLEARN_DTYPE_F32, 0, NULL));
    for (int i = 0; i < 6; i++) CHECK(std[i] >= 0.0f, "BayesianRidge.predict_std[%d] %g < 0", i, (double)std[i]);
    OK(mojolearn_member_free(family, state));
#endif
}

static void lackb2_mlb(void) {
#ifdef MOJOLEARN_EST_MULTILABELBINARIZER
    static const float counts[3] = {2, 1, 0};
    static const float labels[3] = {1, 2, 3};
    static const float yt[6] = {1, 0, 1, 0, 1, 0};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_MULTILABELBINARIZER, 0, NULL, NULL, NULL, NULL, NULL, NULL, &family,
                                     &state));
    OK(mojolearn_member_fit(family, state, counts, 3, 1, MOJOLEARN_DTYPE_F32, labels, 3, 1, MOJOLEARN_DTYPE_F32, NULL,
                            0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL,
                            NULL, NULL, NULL));
    int64_t result = lackb2_result(family, state, MOJOLEARN_OP_INVERSE_TRANSFORM, -1, yt, 2, 3, NULL, 0.0, 0);
    CHECK(result > 0, "MultiLabelBinarizer.inverse_transform refused: %s", last_error());
    if (result > 0) {
        /* the class-coded field answers the LABELS themselves since ABI 14 (lane core-labels-out 2ebb5c4eee: the core
           decodes a class-coded RESULT field of a labelled fit), Python's [(1, 3), (2,)]: read as float64 (the core
           converts), not as int32 codes (rt-classical: it needed 24 bytes for the 3 labels) */
        double got[3] = {-1, -1, -1};
        int64_t rows_n[2] = {-1, -1};
        int64_t rows = -1, bytes = -1, dtype = -1;
        OK(mojolearn_result_get(result, "labels", got, (int64_t)sizeof got, MOJOLEARN_DTYPE_F64, &rows, &bytes,
                                &dtype));
        OK(mojolearn_result_get(result, "counts", rows_n, (int64_t)sizeof rows_n, -1, &rows, &bytes, &dtype));
        CHECK(got[0] == 1.0 && got[1] == 3.0 && got[2] == 2.0 && rows_n[0] == 2 && rows_n[1] == 1,
              "MultiLabelBinarizer.inverse_transform labels %g %g %g counts %lld %lld, want 1 3 2 / 2 1", got[0],
              got[1], got[2], (long long)rows_n[0], (long long)rows_n[1]);
        OK(mojolearn_result_free(result));
    }
    OK(mojolearn_member_free(family, state));
#endif
}

static void smoke_lack_b2(void) {
    lackb2_poly();
    lackb2_support();
    lackb2_bayes();
    lackb2_mlb();
}

#endif
