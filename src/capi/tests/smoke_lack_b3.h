/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lack_b3.h: WHAT LANE LACK-B3 ADDED, FROM PLAIN C (lane lack-b3, 2026-12-07). Included by capi_smoke.c after
 * smoke_lack_b2.h and smoke_p3nlme.h (part `lack_b3`, wired by the WIRE lane); uses its CHECK / OK / last_error,
 * smoke_p3nlme.h's p3n_design / p3n_x / p3n_amt / p3n_fit / p3n_attr / P3N_* and smoke_lack_b2.h's lackb2_result /
 * lackb2_query. Every expectation comes from the old Python package's tests (file:line beside it), never from this
 * library's output:
 *
 *   nmtran       NonlinearMixedEffects.from_nmtran(STREAM) (bindings/mojolearn/tests/test_nmtran_boundary.py:13-29,
 *                without the WT covariate), refused keywords (:126-129), a fit, nm_theta_ of 2 values equal to theta_
 *                (:143-144), nm_omega_ 2 x 2, nm_sigma_ 1 x 1 (:145), to_nmtran a text holding "$THETA" and the
 *                $PROBLEM line (:149-150), to_nmtran of a hand-made state refused naming from_nmtran (:151-152)
 *   radius       RadiusNeighborsClassifier(radius=1.5, metric='minkowski', p=3, outlier_label='most_frequent'): its
 *                effective_metric_params_ holds p (radius_estimators_door.mojo `_effective_metric`); outputs_2d_ of a
 *                one-column y is False (neighbors_knn_native_door.mojo:1232)
 *
 * One small part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_LACK_B3_H
#define MOJOLEARN_SMOKE_LACK_B3_H

#include <math.h>
#include <string.h>

static const char *LACKB3_STREAM =
    "$PROBLEM boundary\n"
    "$INPUT ID TIME AMT DV\n"
    "$DATA data.csv IGNORE=@\n"
    "$SUBROUTINES ADVAN1 TRANS2\n"
    "$PK\n"
    "  CL = THETA(1)*EXP(ETA(1))\n"
    "  V = THETA(2)*EXP(ETA(2))\n"
    "  S1 = V\n"
    "$ERROR\n"
    "  Y = F*(1+EPS(1))\n"
    "$THETA (0, 2) (0, 20)\n"
    "$OMEGA 0.09 0.04\n"
    "$SIGMA 0.01\n"
    "$ESTIMATION METHOD=1 INTERACTION MAXEVAL=3\n"
    "$COVARIANCE\n";

/* NonlinearMixedEffects.from_nmtran(text[, key=int]) */
static int64_t lackb3_from_nmtran(const char *key, int64_t value, int64_t *state) {
    const char *keys[2] = {"control_stream", key};
    int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT};
    double numbers[2] = {0.0, (double)value};
    int64_t integers[2] = {0, value};
    const char *texts[2] = {LACKB3_STREAM, NULL};
    int64_t family = -1;
    *state = 0;
    return mojolearn_estimator_new_named("NonlinearMixedEffects.from_nmtran", key ? 2 : 1, keys, kinds, numbers,
                                         integers, texts, NULL, &family, state);
}

static void lackb3_nmtran(void) {
    p3n_design();
    int64_t m = 0, refused = 0;
    /* test_nmtran_boundary.py:126-129: a value the stream defines, and an unknown keyword, are refused */
    CHECK(lackb3_from_nmtran("max_inner_iter", 50, &m) == 0, "from_nmtran(max_inner_iter=50): %s", last_error());
    if (m) OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
    refused = lackb3_from_nmtran("n_components", 3, &m) != 0;
    CHECK(refused, "from_nmtran(n_components=3) must be refused (unexpected keyword)");
    OK(lackb3_from_nmtran(NULL, 0, &m));
    /* the state simulates its own data (the initial estimates, :138), then fits it */
    float dv[P3N_N];
    OK(p3n_simulate(m, p3n_x, p3n_amt, 3, dv));
    OK(p3n_fit(m, p3n_x, dv, p3n_amt));
    double theta[8], nm[8], buf[16];
    int64_t r = 0, c = 0;
    CHECK(p3n_attr(m, "theta_", theta, 8, &r, &c) == 2, "theta_ has 2 values");
    CHECK(p3n_attr(m, "nm_theta_", nm, 8, &r, &c) == 2, "nm_theta_ has 2 values (:144): %s", last_error());
    CHECK(nm[0] == theta[0] && nm[1] == theta[1], "nm_theta_ is theta_ in NONMEM's order (:144)");
    CHECK(p3n_attr(m, "nm_omega_", buf, 16, &r, &c) == 4 && r == 2 && c == 2, "nm_omega_ is 2 x 2 (:145)");
    CHECK(p3n_attr(m, "nm_sigma_", buf, 16, &r, &c) == 1, "nm_sigma_ is 1 x 1 (:145)");
    /* to_nmtran: a RESULT whose "text" field holds the control stream with "$THETA" and its $PROBLEM line (:150) */
    int64_t query = lackb2_query("NonlinearMixedEffects", "to_nmtran");
    int64_t result = lackb2_result(MOJOLEARN_FAMILY_NLME, m, MOJOLEARN_OP_PREDICT, query, NULL, 0, 0, NULL, 0, 0);
    CHECK(result > 0, "to_nmtran: %s", last_error());
    if (result > 0) {
        static char text[8192];
        int64_t rows = 0, cols = 0, dtype = -1;
        memset(text, 0, sizeof text);
        OK(mojolearn_result_get(result, "text", text, (int64_t)sizeof text - 1, -1, &rows, &cols, &dtype));
        CHECK(strstr(text, "$THETA") != NULL && strstr(text, "$PROBLEM boundary") != NULL,
              "to_nmtran's text holds $THETA and the $PROBLEM line (:150)");
        OK(mojolearn_result_free(result));
    }
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
    /* to_nmtran of a hand-made state names from_nmtran (:151-152) */
    OK(p3n_new(NULL, 0, NULL, 0, &m));
    OK(p3n_fit(m, p3n_x, dv, p3n_amt));
    refused = lackb2_result(MOJOLEARN_FAMILY_NLME, m, MOJOLEARN_OP_PREDICT, query, NULL, 0, 0, NULL, 0, 0) < 0;
    CHECK(refused && strstr(last_error(), "from_nmtran") != NULL, "to_nmtran of a hand-made state: %s",
          last_error());
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
}

static void lackb3_radius(void) {
#ifdef MOJOLEARN_EST_RADIUSNEIGHBORSCLASSIFIER
    static const float x[8] = {0, 0, 1, 0, 3, 3, 4, 3};
    static const float y[4] = {0, 0, 1, 1};
    const char *keys[4] = {"radius", "metric", "p", "outlier_label"};
    int64_t kinds[4] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
    double numbers[4] = {1.5, 0, 3, 0};
    int64_t integers[4] = {0, 0, 3, 0};
    const char *texts[4] = {NULL, "minkowski", NULL, "most_frequent"};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named(MOJOLEARN_EST_RADIUSNEIGHBORSCLASSIFIER, 4, keys, kinds, numbers, integers, texts,
                                     NULL, &family, &state));
    /* y as given (MOJOLEARN_CLASSES_GIVEN, Python's fit(X, y)); classes 0 means targets (rt-classical) */
    OK(mojolearn_member_fit(family, state, x, 4, 2, MOJOLEARN_DTYPE_F32, y, 4, 1, MOJOLEARN_DTYPE_F32, NULL, 0,
                            MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_GIVEN, 0, 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32, 0,
                            NULL, NULL, NULL, NULL, NULL, NULL));
    double p[2] = {0, 0}, flag = -1;
    int64_t r = -1, c = -1, t = -1;
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RADIUSNEIGHBORSCLASSIFIER, state, "effective_metric_params_", p,
                                     (int64_t)sizeof p, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r * c == 1 && p[0] == 3.0, "effective_metric_params_ holds p = 3 (got %lld values)", (long long)(r * c));
    OK(mojolearn_estimator_attribute(MOJOLEARN_EST_RADIUSNEIGHBORSCLASSIFIER, state, "outputs_2d_", &flag,
                                     (int64_t)sizeof flag, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(flag == 0.0, "outputs_2d_ of a one-column y is False");
    OK(mojolearn_member_free(family, state));
#endif
}

static void smoke_lack_b3(void) {
    lackb3_nmtran();
    lackb3_radius();
}

#endif
