/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_lack_b3.h: WHAT LANE LACK-B3 ADDED, FROM PLAIN C (lane lack-b3, 2026-12-07). Included by capi_smoke.c after
 * smoke_lack_b2.h and smoke_p3nlme.h (part `lack_b3`, wired by the WIRE lane); uses its CHECK / OK / last_error,
 * smoke_p3nlme.h's p3n_design / p3n_x / p3n_amt / p3n_fit / p3n_attr / P3N_*; lackb3_result / lackb3_query below
 * (were smoke_lack_b2.h's lackb2_result / lackb2_query, moved here with their last users by lane csmoke2-a). Every
 * expectation comes from the old Python package's tests (file:line beside it), never from this library's output.
 *
 * Lane csmoke2-a (2026-12-09): radius moved to member_cases_csmoke_a.json (lack_b3_lackb3_radius; C recoverable at
 * 830ccb6d3b). nmtran stays, WAITING (FORM NEEDED: a fill rule; its design arrays are built by p3n_design and its
 * data simulated by the state itself before the fit):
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

/* A RESULT method of `state` (X-less unless x is given), its keywords (one INT / BOOL at most); returns the result
 * handle, or -1 when the call refused. */
static int64_t lackb3_result(int64_t family, int64_t state, int64_t op, int64_t query, const float *x, int64_t n,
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

static int64_t lackb3_query(const char *estimator, const char *method) {
    int64_t query = -1;
    OK(mojolearn_estimator_method(estimator, method, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &query));
    return query;
}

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
    int64_t query = lackb3_query("NonlinearMixedEffects", "to_nmtran");
    int64_t result = lackb3_result(MOJOLEARN_FAMILY_NLME, m, MOJOLEARN_OP_PREDICT, query, NULL, 0, 0, NULL, 0, 0);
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
    refused = lackb3_result(MOJOLEARN_FAMILY_NLME, m, MOJOLEARN_OP_PREDICT, query, NULL, 0, 0, NULL, 0, 0) < 0;
    CHECK(refused && strstr(last_error(), "from_nmtran") != NULL, "to_nmtran of a hand-made state: %s",
          last_error());
    OK(mojolearn_member_free(MOJOLEARN_FAMILY_NLME, m));
}

static void smoke_lack_b3(void) {
    lackb3_nmtran();
}

#endif
